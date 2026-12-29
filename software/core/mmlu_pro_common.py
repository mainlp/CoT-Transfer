import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import transformers


REASONING_ROOT = Path(__file__).resolve().parents[2]
MMLU_PRO_EXPERIMENT_DIR = REASONING_ROOT / "experiments" / "mmlu-pro"
DEFAULT_SUBJECTS = "computer science"
CHOICES = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
GPT_OSS_ANALYSIS_MARKER = "<|channel|>analysis<|message|>"
GPT_OSS_FINAL_MARKER = "<|channel|>final<|message|>"
GPT_OSS_FINAL_BRIDGE_MARKER = "<|end|><|start|>assistant<|channel|>final<|message|>"
GPT_OSS_RETURN_MARKER = "<|return|>"
FULL_RUN_MODE = "full"
STOP_AT_THINK_END_THEN_FORCE_ANSWER_RUN_MODE = (
    "stop_at_think_end_then_force_answer"
)


def preprocess_mmlu_pro(dataset_split: Any) -> List[Dict[str, Any]]:
    records = []
    for each in dataset_split:
        item = dict(each)
        item["options"] = [opt for opt in item["options"] if opt != "N/A"]
        records.append(item)
    return records


def _load_local_mmlu_records(path: str) -> List[Dict[str, Any]]:
    dataset_path = Path(path).expanduser()
    if not dataset_path.is_absolute():
        dataset_path = REASONING_ROOT / dataset_path
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")

    if dataset_path.suffix == ".jsonl":
        with dataset_path.open("r", encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
    elif dataset_path.suffix == ".json":
        with dataset_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict):
            for key in ("records", "results", "data", "test"):
                if isinstance(payload.get(key), list):
                    records = payload[key]
                    break
            else:
                raise ValueError(f"Unsupported JSON payload format: {dataset_path}")
        else:
            raise ValueError(f"Unsupported JSON payload format: {dataset_path}")
    else:
        raise ValueError(
            f"Unsupported dataset file extension for {dataset_path}. "
            "Expected .jsonl or .json."
        )

    return preprocess_mmlu_pro(records)


def load_mmlu_pro(dataset_path: Optional[str] = None) -> List[Dict[str, Any]]:
    if dataset_path:
        return _load_local_mmlu_records(dataset_path)

    from datasets import load_dataset

    dataset = load_dataset("TIGER-Lab/MMLU-Pro")
    return preprocess_mmlu_pro(dataset["test"])


def resolve_prompt_file(path: str) -> str:
    prompt_path = Path(path)
    if prompt_path.is_absolute():
        return str(prompt_path)

    candidate = MMLU_PRO_EXPERIMENT_DIR / prompt_path
    if candidate.exists():
        return str(candidate)
    return path


def normalize_label(text: str) -> str:
    return text.replace("/", "-").replace(" ", "_")


def select_by_category(records: List[Dict[str, Any]], subject: str) -> List[Dict[str, Any]]:
    return [each for each in records if each["category"] == subject]


def format_question_prompt(example: Dict[str, Any]) -> str:
    prompt = "Question:\n"
    prompt += example["question"] + "\n"
    prompt += "Options:\n"
    for i, opt in enumerate(example["options"]):
        prompt += f"{CHOICES[i]}. {opt}\n"
    prompt += "Answer:"
    return prompt


def generate_cot_prompt(curr: Dict[str, Any], prompt_file: str) -> str:
    prompt = Path(prompt_file).read_text(encoding="utf-8")
    subject = curr["category"]
    prompt = prompt.replace("{$}", subject) + "\n"
    prompt += format_question_prompt(curr)
    return prompt


def find_source_text(item: Dict[str, Any], source_field: Optional[str]) -> Tuple[str, bool]:
    candidate_fields = [source_field] if source_field else []
    candidate_fields.extend(["model_output", "raw_content", "output_text", "output"])

    for field in candidate_fields:
        if not field:
            continue
        source_text = item.get(field)
        if source_text is not None:
            return source_text, False
    return "", True


def extract_reasoning_prefix(source_text: str) -> Tuple[str, bool]:
    if not source_text:
        return "", False
    if "<|channel|>analysis<|message|>" in source_text:
        return extract_gpt_oss_analysis_prefix(source_text)
    if "</think>" in source_text:
        return source_text.split("</think>", 1)[0], True
    return source_text, False


def extract_reasoning_prefix_by_format(source_text: str, source_format: str) -> Tuple[str, bool]:
    if source_format == "gpt-oss":
        return extract_gpt_oss_analysis_prefix(source_text)
    return extract_reasoning_prefix(source_text)


def extract_answer(text: str) -> Optional[str]:
    if not text:
        return None
    match = re.search(r"answer is \(?([A-J])\)?", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    match = re.search(r".*[aA]nswer:\s*([A-J])", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()

    match = re.search(r"\b([A-J])\b(?!.*\b[A-J]\b)", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None


def load_source_prefix_map(path_list: str, source_field: Optional[str], source_format: str):
    source_map = {}
    total_complete_count = 0
    total_incomplete_count = 0
    total_missing_key_count = 0
    total_missing_source_count = 0

    for path in [each.strip() for each in path_list.split(",") if each.strip()]:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)

        records = data.get("records") or data.get("results") or []
        complete_count = 0
        incomplete_count = 0
        missing_key_count = 0
        missing_source_count = 0

        for item in records:
            question_id = item.get("question_id")
            if question_id is None:
                missing_key_count += 1
                continue

            source_text, missing_source = find_source_text(item, source_field)
            if missing_source:
                missing_source_count += 1

            prefix_text, complete = extract_reasoning_prefix_by_format(
                source_text, source_format
            )
            source_map[int(question_id)] = prefix_text
            if complete:
                complete_count += 1
            else:
                incomplete_count += 1

        total_complete_count += complete_count
        total_incomplete_count += incomplete_count
        total_missing_key_count += missing_key_count
        total_missing_source_count += missing_source_count
        source_label = source_field or "model_output|raw_content|output_text|output"
        print(
            f"Loaded source results from {path} field {source_label} "
            f"(source_format={source_format}): {len(records)} raw items"
        )

    print(
        f"Merged source results: {len(source_map)} items "
        f"(complete={total_complete_count}, incomplete={total_incomplete_count}, "
        f"missing_question_id={total_missing_key_count}, "
        f"missing_source_field={total_missing_source_count})"
    )
    return source_map


def extract_gpt_oss_analysis_prefix(source_text: str) -> Tuple[str, bool]:
    if not source_text:
        return "", False

    text = source_text
    if GPT_OSS_ANALYSIS_MARKER in text:
        text = text.split(GPT_OSS_ANALYSIS_MARKER, 1)[1]

    if GPT_OSS_FINAL_BRIDGE_MARKER in text:
        return text.split(GPT_OSS_FINAL_BRIDGE_MARKER, 1)[0].strip(), True
    if GPT_OSS_FINAL_MARKER in text:
        return text.split(GPT_OSS_FINAL_MARKER, 1)[0].strip(), True
    if GPT_OSS_RETURN_MARKER in text:
        return text.split(GPT_OSS_RETURN_MARKER, 1)[0].strip(), True

    return text.strip(), False


def count_tokens(tokenizer: Any, text: str) -> int:
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def split_text_into_sentences(tokenizer: Any, text: str) -> List[str]:
    if not text:
        return []

    text = text.strip()
    if not text:
        return []

    paragraphs = re.split(r"\n\s*\n", text)
    sentences: List[str] = []
    sentence_pattern = re.compile(
        r".+?(?:[\u3002\uFF01\uFF1F!?]+(?:\s+|$)|\.(?:\s+|$)|\n|$)",
        re.S,
    )

    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        parts = [part.strip() for part in sentence_pattern.findall(paragraph) if part.strip()]
        if not parts:
            parts = [paragraph]

        refined_parts: List[str] = []
        for part in parts:
            if count_tokens(tokenizer, part) > 200 and "\n" in part:
                subparts = [item.strip() for item in part.split("\n") if item.strip()]
                refined_parts.extend(subparts or [part])
            else:
                refined_parts.append(part)

        sentences.extend(refined_parts)

    return sentences


def split_text_by_minor_delimiters(text: str) -> List[str]:
    """按次级标点（,;:，；：、）分割文本"""
    if not text:
        return []

    parts = re.findall(r".+?(?:[,;:，；：、]+(?:\s+|$)|$)", text.strip(), re.S)
    return [part.strip() for part in parts if part.strip()]


def split_by_token_count(tokenizer: Any, text: str, target_parts: int = 2) -> List[str]:
    """最激进：按token数量将文本大致平均分成指定份数"""
    if not text or target_parts <= 1:
        return [text]
    
    # 对文本进行token化
    tokens = tokenizer.encode(text, add_special_tokens=False)
    total_tokens = len(tokens)
    
    if total_tokens < target_parts * 2:  # 如果token太少，无法有效分割
        return [text]
    
    # 计算每份的目标token数量
    target_tokens_per_part = total_tokens // target_parts
    
    parts = []
    start_idx = 0
    
    for i in range(target_parts - 1):
        target_end = (i + 1) * target_tokens_per_part
        # 找到最接近目标位置的token边界
        end_idx = min(target_end, total_tokens)
        
        # 尝试找到词边界（空格位置）
        while end_idx > start_idx and end_idx < total_tokens:
            # 解码当前片段，看是否在词边界
            partial_text = tokenizer.decode(tokens[start_idx:end_idx])
            if partial_text.endswith(' ') or partial_text.endswith('\n'):
                break
            end_idx += 1
        
        if end_idx <= start_idx:
            end_idx = start_idx + max(1, (total_tokens - start_idx) // (target_parts - i))
        
        part_text = tokenizer.decode(tokens[start_idx:end_idx]).strip()
        if part_text:
            parts.append(part_text)
        start_idx = end_idx
    
    # 添加最后一部分
    if start_idx < total_tokens:
        last_part = tokenizer.decode(tokens[start_idx:]).strip()
        if last_part:
            parts.append(last_part)
    
    # 如果分割失败，返回原文本
    if len(parts) < target_parts and len(parts) > 0:
        return [text]
    
    return parts


def refine_sentences_to_avoid_empty_chunks(
    tokenizer: Any,
    sentences: List[str],
    target_count: int,
) -> List[str]:
    """逐步尝试更激进的分割策略直到达到目标数量"""
    if target_count <= len(sentences):
        return sentences

    refined = list(sentences)
    
    # 分割策略列表，从温和到激进
    split_strategies = [
        ("minor_delimiters", split_text_by_minor_delimiters),
    ]
    
    strategy_idx = 0
    while len(refined) < target_count and strategy_idx < len(split_strategies):
        strategy_name, split_func = split_strategies[strategy_idx]
        split_idx = -1
        split_parts: List[str] = []
        split_score = 0

        for idx, sentence in enumerate(refined):
            parts = split_func(sentence)
            if len(parts) <= 1:
                continue

            token_count = count_tokens(tokenizer, sentence)
            if token_count > split_score:
                split_idx = idx
                split_parts = parts
                split_score = token_count

        if split_idx < 0:
            # 当前策略无法继续分割，尝试下一个更激进的策略
            strategy_idx += 1
        else:
            # 找到可分割的句子，应用分割
            refined = refined[:split_idx] + split_parts + refined[split_idx + 1 :]

    # 如果所有策略都用尽但仍未达到目标数量，使用最激进的token-based分割
    while len(refined) < target_count:
        # 找到token数量最多的chunk
        max_tokens = 0
        split_idx = -1
        
        for idx, sentence in enumerate(refined):
            token_count = count_tokens(tokenizer, sentence)
            if token_count > max_tokens and token_count >= 1:  # 至少需要1个token才能分割
                max_tokens = token_count
                split_idx = idx
        
        if split_idx < 0:
            # 没有可分割的chunk了，将所有剩余chunks分解成单个token
            token_chunks = []
            for chunk in refined:
                if not chunk:
                    continue
                tokens = tokenizer.encode(chunk, add_special_tokens=False)
                if not tokens:
                    token_chunks.append(chunk)
                    continue
                # 将每个token解码回文本
                for token in tokens:
                    token_text = tokenizer.decode([token]).strip()
                    if token_text:  # 只保留非空的token文本
                        token_chunks.append(token_text)
            refined = token_chunks
            break  # 退出循环，因为已经处理了所有chunks
        
        # 使用token-based分割将最长的chunk分成两部分
        longest_chunk = refined[split_idx]
        split_parts = split_by_token_count(tokenizer, longest_chunk, 2)
        
        if len(split_parts) <= 1:
            # 分割失败，将这个chunk分解成单个token
            token_parts = []
            if longest_chunk:
                tokens = tokenizer.encode(longest_chunk, add_special_tokens=False)
                if not tokens:
                    token_parts.append(longest_chunk)
                else:
                    # 将每个token解码回文本
                    for token in tokens:
                        token_text = tokenizer.decode([token]).strip()
                        if token_text:  # 只保留非空的token文本
                            token_parts.append(token_text)
            refined = refined[:split_idx] + token_parts + refined[split_idx + 1 :]
        else:
            # 替换为分割后的部分
            refined = refined[:split_idx] + split_parts + refined[split_idx + 1 :]

    return refined


def split_sentences_into_balanced_chunks(
    tokenizer: Any,
    text: str,
    num_chunks: int,
) -> List[str]:
    sentences = split_text_into_sentences(tokenizer, text)
    if not sentences:
        return [""] * num_chunks

    target_count = max(num_chunks, 10)
    sentences = refine_sentences_to_avoid_empty_chunks(
        tokenizer=tokenizer,
        sentences=sentences,
        target_count=target_count,
    )
    
    # 如果未达到目标句数，打印警告
    if len(sentences) < target_count:
        import warnings
        warnings.warn(
            f"Failed to split text into {target_count} chunks. "
            f"Only achieved {len(sentences)} chunks. "
            f"Text may be too short or lack sufficient delimiters.",
            UserWarning
        )

    sentence_token_lengths = [count_tokens(tokenizer, sentence) for sentence in sentences]
    total_tokens = sum(sentence_token_lengths)
    if total_tokens == 0:
        return [text.strip()] + [""] * max(num_chunks - 1, 0)

    if num_chunks <= 0:
        return []

    if num_chunks >= len(sentences):
        chunks = [sentence.strip() for sentence in sentences]
        chunks.extend([""] * (num_chunks - len(chunks)))
        return chunks

    target = total_tokens / num_chunks
    n = len(sentences)
    prefix_sums = [0]
    for length in sentence_token_lengths:
        prefix_sums.append(prefix_sums[-1] + length)

    def segment_cost(start: int, end: int) -> float:
        segment_tokens = prefix_sums[end] - prefix_sums[start]
        diff = segment_tokens - target
        return diff * diff

    dp = [[float("inf")] * (n + 1) for _ in range(num_chunks + 1)]
    prev = [[-1] * (n + 1) for _ in range(num_chunks + 1)]
    dp[0][0] = 0.0

    for chunk_count in range(1, num_chunks + 1):
        for end in range(chunk_count, n + 1):
            for start in range(chunk_count - 1, end):
                candidate = dp[chunk_count - 1][start] + segment_cost(start, end)
                if candidate < dp[chunk_count][end]:
                    dp[chunk_count][end] = candidate
                    prev[chunk_count][end] = start

    boundaries: List[int] = [n]
    current_end = n
    current_chunk_count = num_chunks
    while current_chunk_count > 0:
        start = prev[current_chunk_count][current_end]
        if start < 0:
            return [text.strip()] + [""] * max(num_chunks - 1, 0)
        boundaries.append(start)
        current_end = start
        current_chunk_count -= 1

    boundaries.reverse()
    chunks: List[str] = []
    for start, end in zip(boundaries, boundaries[1:]):
        chunks.append(" ".join(sentences[start:end]).strip())

    return chunks


def build_cumulative_prefixes_from_solution(
    tokenizer: Any,
    solution_text: str,
    num_parts: int,
) -> List[str]:
    chunks = split_sentences_into_balanced_chunks(
        tokenizer=tokenizer,
        text=solution_text,
        num_chunks=num_parts,
    )
    prefixes: List[str] = []
    current_parts: List[str] = []

    for chunk in chunks:
        if chunk.strip():
            current_parts.append(chunk.strip())
        prefixes.append("\n\n".join(current_parts).strip())

    return prefixes


def load_prepared_prefix_map(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    prepared_map = {}
    for item in payload.get("prepared_prefixes", []):
        question_id = item.get("question_id")
        if question_id is None:
            continue
        prepared_map[int(question_id)] = item

    return payload, prepared_map


def build_prepared_prefix_payload_from_source_results(
    path_list: str,
    tokenizer_name: str,
    source_model_label: str,
    source_field: Optional[str],
    source_format: str,
    num_progressive_steps: int,
):
    tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_name)
    source_map = load_source_prefix_map(path_list, source_field, source_format)

    prepared_prefixes = []
    for question_id, full_solution in sorted(source_map.items()):
        progressive_solutions = build_cumulative_prefixes_from_solution(
            tokenizer=tokenizer,
            solution_text=full_solution,
            num_parts=num_progressive_steps,
        )
        prepared_prefixes.append(
            {
                "question_id": int(question_id),
                "full_solution": full_solution,
                "full_solution_tokens": count_tokens(tokenizer, full_solution),
                "progressive_solutions": progressive_solutions,
                "progressive_solution_tokens": [
                    count_tokens(tokenizer, partial_solution)
                    for partial_solution in progressive_solutions
                ],
            }
        )

    payload = {
        "source_results_path": path_list,
        "source_tokenizer_name": tokenizer_name,
        "source_model_label": source_model_label,
        "source_field": source_field,
        "source_format": source_format,
        "num_progressive_steps": num_progressive_steps,
        "prepared_prefixes": prepared_prefixes,
    }
    prepared_map = {
        int(item["question_id"]): item
        for item in prepared_prefixes
        if item.get("question_id") is not None
    }
    print(
        f"Built prepared prefixes inline from source results: {len(prepared_prefixes)} items, "
        f"source_model={source_model_label}, tokenizer={tokenizer_name}"
    )
    return payload, prepared_map


def build_summary(corr, wrong, extraction_failed):
    total = corr + wrong
    accuracy = corr / total if total else 0.0
    extraction_failed_rate = extraction_failed / total if total else 0.0
    extraction_success_rate = 1.0 - extraction_failed_rate if total else 0.0
    return {
        "accuracy": accuracy,
        "corr": corr,
        "wrong": wrong,
        "total": total,
        "extraction_failed": extraction_failed,
        "extraction_failed_rate": extraction_failed_rate,
        "extraction_success_rate": extraction_success_rate,
    }


def summarize_records(records):
    corr = sum(1 for each in records if each["scored_correct"])
    wrong = len(records) - corr
    extraction_failed = sum(1 for each in records if each["extraction_failed"])
    summary = build_summary(corr, wrong, extraction_failed)
    summary["question_count"] = len(records)
    return summary


def summarize_progressive_records(
    records,
    num_steps,
    expected_total_per_step: Optional[int] = None,
):
    if num_steps <= 0:
        return None
    grouped = {}
    for each in records:
        grouped.setdefault(each.get("step_idx", 1), []).append(each)

    has_zero_step = 0 in grouped
    step_start = 0 if has_zero_step else 1

    accuracy_by_step = {}
    num_correct_by_step = {}
    extraction_failed_by_step = {}
    num_total_by_step = {}
    for step_idx in range(step_start, num_steps + 1):
        step_records = grouped.get(step_idx, [])
        summary = summarize_records(step_records)
        accuracy_by_step[f"step_{step_idx}"] = summary["accuracy"]
        num_correct_by_step[f"step_{step_idx}"] = summary["corr"]
        extraction_failed_by_step[f"step_{step_idx}"] = summary["extraction_failed"]
        num_total_by_step[f"step_{step_idx}"] = summary["total"]

    if expected_total_per_step is None:
        has_sample_idx = any(each.get("sample_idx") is not None for each in records)
        if has_sample_idx:
            expected_total_per_step = len(
                {
                    (each["question_id"], each.get("sample_idx"))
                    for each in records
                }
            )
        else:
            expected_total_per_step = len({each["question_id"] for each in records})
    missing_by_step = {
        step_name: max(expected_total_per_step - step_total, 0)
        for step_name, step_total in num_total_by_step.items()
    }

    return {
        "num_steps": num_steps,
        "includes_zero_progressive_step": has_zero_step,
        "accuracy_by_step": accuracy_by_step,
        "num_correct_by_step": num_correct_by_step,
        "extraction_failed_by_step": extraction_failed_by_step,
        "num_total_by_step": num_total_by_step,
        "num_missing_by_step": missing_by_step,
        "num_total_per_step": expected_total_per_step,
    }


def get_token_length(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def finalize_records(records):
    for each in records:
        if not each["pred"]:
            each["extraction_failed"] = True
            each["scored_correct"] = False
        else:
            each["extraction_failed"] = False
            each["scored_correct"] = each["pred"] == each["answer"]


def save_res(records, output_path, extra_payload=None):
    summary = summarize_records(records)
    output_payload = {"summary": summary, "results": records}
    if extra_payload:
        output_payload.update(extra_payload)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fo:
        json.dump(output_payload, fo, ensure_ascii=False, indent=2)
    return summary


def aggregate_metrics(records, elapsed_seconds):
    subject_metrics = {}
    grouped_records = {}
    for each in records:
        grouped_records.setdefault(each["category"], []).append(each)

    total_questions = len(records)
    for subject, subject_records in sorted(grouped_records.items()):
        summary = summarize_records(subject_records)
        question_count = len(subject_records)
        subject_elapsed_seconds = (
            elapsed_seconds * question_count / total_questions if total_questions else 0.0
        )
        subject_metrics[subject] = {
            "accuracy": summary["accuracy"],
            "corr": summary["corr"],
            "wrong": summary["wrong"],
            "extraction_failed": summary["extraction_failed"],
            "question_count": question_count,
            "avg_input_tokens": sum(each["input_tokens"] for each in subject_records)
            / max(question_count, 1),
            "max_input_tokens": max((each["input_tokens"] for each in subject_records), default=0),
            "avg_output_tokens": sum(each["output_tokens"] for each in subject_records)
            / max(question_count, 1),
            "max_output_tokens": max((each["output_tokens"] for each in subject_records), default=0),
            "elapsed_seconds": subject_elapsed_seconds,
            "questions_per_second": (
                question_count / subject_elapsed_seconds if subject_elapsed_seconds > 0 else 0.0
            ),
        }

    overall_summary = summarize_records(records)
    overall_metrics = {
        "accuracy": overall_summary["accuracy"],
        "corr": overall_summary["corr"],
        "wrong": overall_summary["wrong"],
        "extraction_failed": overall_summary["extraction_failed"],
        "question_count": total_questions,
        "avg_input_tokens": sum(each["input_tokens"] for each in records) / max(total_questions, 1),
        "max_input_tokens": max((each["input_tokens"] for each in records), default=0),
        "avg_output_tokens": sum(each["output_tokens"] for each in records) / max(total_questions, 1),
        "max_output_tokens": max((each["output_tokens"] for each in records), default=0),
        "elapsed_seconds": elapsed_seconds,
        "questions_per_second": total_questions / elapsed_seconds if elapsed_seconds > 0 else 0.0,
    }
    return subject_metrics, overall_metrics


def format_subject_summary(subject, metrics):
    return (
        f"{subject}: questions={metrics['question_count']}, "
        f"acc={metrics['accuracy']:.4f}, "
        f"extraction_failed={metrics['extraction_failed']}, "
        f"avg_input_tokens={metrics['avg_input_tokens']:.1f}, "
        f"max_input_tokens={metrics['max_input_tokens']}, "
        f"avg_output_tokens={metrics['avg_output_tokens']:.1f}, "
        f"max_output_tokens={metrics['max_output_tokens']}, "
        f"time={metrics['elapsed_seconds']:.2f}s, "
        f"qps={metrics['questions_per_second']:.2f}"
    )


def save_run_summary(subject_metrics, overall_metrics, output_path, args, progressive_summary=None):
    num_progressive_steps = getattr(args, "num_progressive_steps", 1)
    sampling_lines = [f"decode_mode={args.decode_mode}"]
    if args.run_mode == STOP_AT_THINK_END_THEN_FORCE_ANSWER_RUN_MODE:
        sampling_lines.extend(
            [
                "first_pass_stop=</think>",
                f"first_pass_temperature={args.runtime_sampling_kwargs.get('temperature')}",
                f"first_pass_top_p={args.runtime_sampling_kwargs.get('top_p')}",
            ]
        )
    else:
        sampling_lines.extend(
            [
                f"temperature={args.runtime_sampling_kwargs.get('temperature')}",
                f"top_p={args.runtime_sampling_kwargs.get('top_p')}",
            ]
        )
    if "top_k" in args.runtime_sampling_kwargs:
        prefix = (
            "first_pass"
            if args.run_mode == STOP_AT_THINK_END_THEN_FORCE_ANSWER_RUN_MODE
            else ""
        )
        key = f"{prefix}_top_k" if prefix else "top_k"
        sampling_lines.append(f"{key}={args.runtime_sampling_kwargs.get('top_k')}")
    if "min_p" in args.runtime_sampling_kwargs:
        prefix = (
            "first_pass"
            if args.run_mode == STOP_AT_THINK_END_THEN_FORCE_ANSWER_RUN_MODE
            else ""
        )
        key = f"{prefix}_min_p" if prefix else "min_p"
        sampling_lines.append(f"{key}={args.runtime_sampling_kwargs.get('min_p')}")
    max_tokens_key = (
        "first_pass_max_tokens"
        if args.run_mode == STOP_AT_THINK_END_THEN_FORCE_ANSWER_RUN_MODE
        else "max_tokens"
    )
    sampling_lines.append(
        f"{max_tokens_key}={args.runtime_sampling_kwargs.get('max_tokens')}"
    )
    if args.run_mode == STOP_AT_THINK_END_THEN_FORCE_ANSWER_RUN_MODE:
        sampling_lines.append(
            f"force_answer_temperature={args.force_answer_sampling_kwargs.get('temperature')}"
        )
        sampling_lines.append(
            f"force_answer_top_p={args.force_answer_sampling_kwargs.get('top_p')}"
        )
        if "top_k" in args.force_answer_sampling_kwargs:
            sampling_lines.append(
                f"force_answer_top_k={args.force_answer_sampling_kwargs.get('top_k')}"
            )
        if "min_p" in args.force_answer_sampling_kwargs:
            sampling_lines.append(
                f"force_answer_min_p={args.force_answer_sampling_kwargs.get('min_p')}"
            )
        sampling_lines.append(
            f"force_answer_max_tokens={args.force_answer_sampling_kwargs.get('max_tokens')}"
        )
    lines = [
        f"run_mode={args.run_mode}",
        f"selected_subjects={args.selected_subjects}",
        f"num_progressive_steps={num_progressive_steps}",
        *sampling_lines,
        "",
        "------category level sta------",
    ]
    for subject, metrics in sorted(subject_metrics.items()):
        lines.append(format_subject_summary(subject, metrics))

    lines.extend(
        [
            "",
            "------overall sta------",
            f"questions={overall_metrics['question_count']}",
            f"accuracy={overall_metrics['accuracy']:.4f}",
            f"corr={overall_metrics['corr']}",
            f"wrong={overall_metrics['wrong']}",
            f"extraction_failed={overall_metrics['extraction_failed']}",
            f"avg_input_tokens={overall_metrics['avg_input_tokens']:.1f}",
            f"max_input_tokens={overall_metrics['max_input_tokens']}",
            f"avg_output_tokens={overall_metrics['avg_output_tokens']:.1f}",
            f"max_output_tokens={overall_metrics['max_output_tokens']}",
            f"time={overall_metrics['elapsed_seconds']:.2f}s",
            (
                f"qps={overall_metrics['questions_per_second']:.2f}"
                if overall_metrics["elapsed_seconds"] > 0
                else "qps=0.00"
            ),
        ]
    )

    if progressive_summary:
        lines.extend(["", "------progressive sta------"])
        for step_name, accuracy in progressive_summary["accuracy_by_step"].items():
            lines.append(
                f"{step_name}: acc={accuracy:.4f}, "
                f"corr={progressive_summary['num_correct_by_step'][step_name]}, "
                f"extraction_failed={progressive_summary['extraction_failed_by_step'][step_name]}"
            )

    with open(output_path, "w", encoding="utf-8") as fo:
        fo.write("\n".join(lines) + "\n")


def get_source_model_label(args) -> str:
    source_model_label = getattr(args, "source_model_label", None)
    if source_model_label:
        return source_model_label
    return "source"


def build_result_stem(input_args) -> str:
    run_mode = input_args.run_mode
    prepared_prefixes_path = getattr(input_args, "prepared_prefixes_path", None)
    source_results_path = getattr(input_args, "source_results_path", None)
    num_progressive_steps = getattr(input_args, "num_progressive_steps", 1)
    num_samples = getattr(input_args, "num_samples", 1)
    sample_idx_offset = getattr(input_args, "sample_idx_offset", 0)
    has_prefill_source = run_mode not in {FULL_RUN_MODE, "eval"} and (
        prepared_prefixes_path or source_results_path
    )

    if run_mode in {FULL_RUN_MODE, "eval"}:
        return ""
    if run_mode == STOP_AT_THINK_END_THEN_FORCE_ANSWER_RUN_MODE:
        return "stop_at_think_end_then_force_answer"

    stem_parts = []
    if has_prefill_source:
        stem_parts.append("prefill")
        if num_progressive_steps > 1:
            stem_parts.append(f"progressive{num_progressive_steps}")
        stem_parts.append(f"from_{normalize_label(get_source_model_label(input_args))}")

    stem_parts.append(run_mode)
    if isinstance(num_samples, int) and num_samples > 1:
        start_idx = int(sample_idx_offset) + 1
        end_idx = int(sample_idx_offset) + int(num_samples)
        stem_parts.append(f"sample{start_idx}to{end_idx}")
    return "_".join(stem_parts)


def args_generate_path(input_args):
    model_name = input_args.model.split("/")[-1]
    subjects = normalize_label(input_args.selected_subjects.replace(",", "-"))
    return [model_name, build_result_stem(input_args), subjects]


def build_default_output_path(base_save_dir: str, model_name: str, subject_label: str, stem: str) -> str:
    save_result_dir = os.path.join(base_save_dir, model_name)
    os.makedirs(save_result_dir, exist_ok=True)
    filename = f"{model_name}_vllm_mmlu_pro_{subject_label}"
    if stem:
        filename += f"_{stem}"
    filename += ".json"
    return os.path.join(
        save_result_dir,
        filename,
    )


def resolve_prepared_prefix_map(args):
    prepared_prefix_map = None
    if args.run_mode == FULL_RUN_MODE:
        return prepared_prefix_map

    if args.prepared_prefixes_path:
        prepared_payload, prepared_prefix_map = load_prepared_prefix_map(args.prepared_prefixes_path)
        if args.source_model_label is None:
            args.source_model_label = (
                prepared_payload.get("source_model_label")
                or prepared_payload.get("source_tokenizer_name")
                or "source"
            )
        prepared_num_steps = prepared_payload.get("num_progressive_steps")
        if prepared_num_steps != args.num_progressive_steps:
            raise ValueError(
                f"Prepared prefixes were built with num_progressive_steps={prepared_num_steps}, "
                f"but the run requested {args.num_progressive_steps}."
            )
        print(
            f"Resolved prepared prefill config: source_model={args.source_model_label}, "
            f"prepared_prefixes_path={args.prepared_prefixes_path}"
        )
        return prepared_prefix_map

    source_tokenizer_name = args.source_tokenizer_name or args.model
    source_model_label = args.source_model_label or source_tokenizer_name.split("/")[-1]
    prepared_payload, prepared_prefix_map = build_prepared_prefix_payload_from_source_results(
        path_list=args.source_results_path,
        tokenizer_name=source_tokenizer_name,
        source_model_label=source_model_label,
        source_field=args.source_field,
        source_format=args.source_format,
        num_progressive_steps=args.num_progressive_steps,
    )
    args.source_model_label = prepared_payload["source_model_label"]
    print(
        f"Resolved inline source-result prefill config: source_model={args.source_model_label}, "
        f"source_results_path={args.source_results_path}, "
        f"source_tokenizer_name={prepared_payload['source_tokenizer_name']}"
    )
    return prepared_prefix_map


def select_subject_records(selected_subjects: str, dataset_path: Optional[str] = None):
    full_test_df = load_mmlu_pro(dataset_path=dataset_path)
    all_subjects = sorted({each["category"] for each in full_test_df})

    if selected_subjects == "all":
        chosen_subjects = all_subjects
    else:
        chosen_subjects = []
        requested = selected_subjects.split(",")
        for subject in all_subjects:
            for each in requested:
                if each.replace(" ", "_") in subject.replace(" ", "_"):
                    chosen_subjects.append(subject)
                    break

    selected_test_df = []
    for subject in chosen_subjects:
        selected_test_df.extend(select_by_category(full_test_df, subject))
    return chosen_subjects, selected_test_df


def build_output_paths(args):
    base_save_dir = args.save_dir or str(REASONING_ROOT / "runs" / "mmlu-pro")
    os.makedirs(base_save_dir, exist_ok=True)
    path_parts = args_generate_path(args)
    model_name = path_parts[0]
    subject_label = path_parts[-1]
    result_stem = path_parts[1]
    file_prefix = f"{model_name}_vllm_mmlu_pro_{subject_label}"
    if result_stem:
        file_prefix += f"_{result_stem}"
    time_str = time.strftime("%m-%d_%H-%M", time.localtime())
    save_summary_dir = os.path.join(base_save_dir, "summary")
    os.makedirs(save_summary_dir, exist_ok=True)
    return (
        build_default_output_path(base_save_dir, model_name, subject_label, result_stem),
        os.path.join(save_summary_dir, f"{file_prefix}_{time_str}_summary.txt"),
    )
