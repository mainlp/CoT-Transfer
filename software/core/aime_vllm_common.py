import json
import re
from datetime import datetime, timezone
from os import getenv
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


REASONING_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_NAME = str(
    REASONING_ROOT / "data" / "aime_2024_2026_i_ii_unboxed_last.jsonl"
)
DEFAULT_DATASET_SPLIT = "train"
DEFAULT_CONFIG_PATH = REASONING_ROOT / "configs" / "sampling_params_by_model.json"

MATHARENA_AIME_DATASETS = {
    (2024, "I"): "MathArena/aime_2024_I",
    (2024, "II"): "MathArena/aime_2024_II",
    (2025, "I"): "MathArena/aime_2025",
    (2025, "II"): "MathArena/aime_2025",
    (2026, "I"): "MathArena/aime_2026",
    (2026, "II"): "MathArena/aime_2026",
}


# Chat-template / reasoning-prefill behavior by model family.
#
# Modes:
# - gpt_oss:
#     Uses the GPT-OSS reasoning format, which is handled separately.
# - template_has_think:
#     The rendered assistant prompt is already inside an active <think> block,
#     so we should append reasoning directly and only close with </think>.
# - template_needs_think:
#     The rendered assistant prompt does not open a <think> block for us,
#     so we must prepend <think> before injecting reasoning.
# - template_unknown:
#     Fallback when we do not yet know the model's exact chat-template behavior.
THINKING_PREFILL_STYLE_RULES: Tuple[Tuple[str, str], ...] = (
    ("gpt-oss", "gpt_oss"),
    ("deepseek", "template_has_think"),
    ("qwen3-thinking", "template_has_think"),
    ("smollm3", "template_needs_think"),
    ("qwen3", "template_needs_think"),
    ("qwen", "template_needs_think"),
)


def get_model_label(model_name: str) -> str:
    return model_name.split("/")[-1]


def get_dataset_label(dataset_name: str) -> str:
    label = Path(dataset_name.rstrip("/")).name
    if label.endswith(".jsonl"):
        label = label[: -len(".jsonl")]
    elif label.endswith(".json"):
        label = label[: -len(".json")]
    return label


def normalize_aime_result_label(label: str) -> str:
    if label.endswith("_unboxed_last"):
        return label[: -len("_unboxed_last")]
    return label


def get_dataset_metadata_name(dataset_name: str, dataset_path: Optional[str] = None) -> str:
    if dataset_path:
        return normalize_aime_result_label(get_dataset_label(dataset_path))
    return normalize_aime_result_label(get_dataset_label(dataset_name))


def get_reasoning_root() -> Path:
    return REASONING_ROOT


def get_default_config_path() -> str:
    return str(DEFAULT_CONFIG_PATH)


def get_data_path(filename: str) -> str:
    return str(REASONING_ROOT / "data" / filename)


def build_timing_metadata(start_time: float, end_time: float) -> Dict[str, Any]:
    return {
        "started_at_utc": datetime.fromtimestamp(start_time, tz=timezone.utc).isoformat(),
        "ended_at_utc": datetime.fromtimestamp(end_time, tz=timezone.utc).isoformat(),
        "elapsed_seconds": end_time - start_time,
    }


def resolve_path_from_root(path: str) -> str:
    candidate = Path(path)
    if candidate.is_absolute():
        return str(candidate)
    return str(REASONING_ROOT / candidate)


def load_matharena_aime_records() -> List[Dict[str, Any]]:
    """Load and combine AIME 2024-I through 2026-II from Hugging Face."""
    from datasets import load_dataset

    records: List[Dict[str, Any]] = []
    for (year, exam), dataset_name in MATHARENA_AIME_DATASETS.items():
        rows = list(load_dataset(dataset_name, split="train"))
        if year >= 2025:
            start = 0 if exam == "I" else 15
            rows = rows[start : start + 15]
        for problem_idx, row in enumerate(rows, start=1):
            records.append(
                {
                    "id": len(records) + 1,
                    "source_year": year,
                    "source_exam": exam,
                    "source_problem_id": problem_idx,
                    "problem": row["problem"],
                    "answer": row["answer"],
                }
            )
    return records


def resolve_existing_path(path: str) -> Optional[str]:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = Path(resolve_path_from_root(str(candidate)))
    if candidate.exists():
        return str(candidate.resolve())
    return None


def resolve_hf_cache_snapshot_path(cache_root: Path, model_name: str) -> Optional[str]:
    repo_dir = cache_root / f"models--{model_name.replace('/', '--')}"
    if not repo_dir.exists():
        return None

    refs_main = repo_dir / "refs" / "main"
    if refs_main.exists():
        revision = refs_main.read_text(encoding="utf-8").strip()
        if revision:
            snapshot_dir = repo_dir / "snapshots" / revision
            if snapshot_dir.exists():
                return str(snapshot_dir.resolve())

    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.exists():
        return None
    snapshot_candidates = [p for p in snapshots_dir.iterdir() if p.is_dir()]
    if not snapshot_candidates:
        return None
    newest_snapshot = max(snapshot_candidates, key=lambda p: p.stat().st_mtime)
    return str(newest_snapshot.resolve())


def resolve_model_load_path(
    model_name: str,
    local_model_path: Optional[str] = None,
    local_model_root: Optional[str] = None,
) -> str:
    direct_path = resolve_existing_path(model_name)
    if direct_path is not None:
        return direct_path

    if local_model_path:
        resolved_local_path = resolve_existing_path(local_model_path)
        if resolved_local_path is None:
            raise FileNotFoundError(
                "Configured local model path does not exist: "
                f"{resolve_path_from_root(local_model_path)}"
            )
        return resolved_local_path

    root_candidates: List[str] = []
    if local_model_root:
        root_candidates.append(local_model_root)
    for env_key in (
        "REASONING_LOCAL_MODEL_ROOT",
        "LOCAL_MODEL_ROOT",
        "HF_MODEL_ROOT",
    ):
        env_value = getenv(env_key)
        if env_value:
            root_candidates.append(env_value)

    seen_roots = set()
    model_label = get_model_label(model_name)
    for root in root_candidates:
        if root in seen_roots:
            continue
        seen_roots.add(root)

        root_path_str = resolve_existing_path(root)
        if root_path_str is None:
            continue
        root_path = Path(root_path_str)
        for candidate in (
            root_path / model_name,
            root_path / model_label,
            root_path / model_name.replace("/", "--"),
        ):
            if candidate.exists():
                return str(candidate.resolve())
        hf_cache_snapshot = resolve_hf_cache_snapshot_path(root_path, model_name)
        if hf_cache_snapshot is not None:
            return hf_cache_snapshot

    return model_name


def load_data_records(
    dataset_name: str,
    dataset_split: str,
    dataset_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    local_dataset_path = dataset_path
    if local_dataset_path is None:
        dataset_name_path = Path(dataset_name)
        if dataset_name_path.suffix in {".jsonl", ".json"}:
            local_dataset_path = dataset_name

    if local_dataset_path:
        resolved_path = Path(resolve_path_from_root(local_dataset_path))
        if not resolved_path.exists():
            default_path = Path(DEFAULT_DATASET_NAME)
            if resolved_path == default_path:
                raw_records = load_matharena_aime_records()
            else:
                raise FileNotFoundError(f"Dataset path does not exist: {resolved_path}")

        elif resolved_path.suffix == ".jsonl":
            with resolved_path.open("r", encoding="utf-8") as handle:
                raw_records = [json.loads(line) for line in handle if line.strip()]
        elif resolved_path.suffix == ".json":
            with resolved_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if isinstance(payload, list):
                raw_records = payload
            elif isinstance(payload, dict) and isinstance(payload.get("results"), list):
                raw_records = payload["results"]
            else:
                raise ValueError(
                    f"Unsupported JSON dataset payload format: {resolved_path}"
                )
        else:
            raise ValueError(
                f"Unsupported dataset file extension for {resolved_path}. "
                "Expected .jsonl or .json."
            )
    else:
        from datasets import load_dataset

        raw_records = list(load_dataset(dataset_name, split=dataset_split))

    normalized_records: List[Dict[str, Any]] = []
    for index, sample in enumerate(raw_records):
        if not isinstance(sample, dict):
            raise ValueError(f"Dataset row {index} is not a JSON object: {sample!r}")

        problem = sample.get("problem")
        if problem is None:
            problem = sample.get("problem_markdown")
        if problem is None:
            raise KeyError(
                f"Dataset row {index} is missing both 'problem' and 'problem_markdown'."
            )

        if "answer" not in sample:
            raise KeyError(f"Dataset row {index} is missing required field 'answer'.")

        problem_idx = sample.get("problem_idx", sample.get("id", index))
        normalized = dict(sample)
        normalized["problem"] = problem
        normalized["answer"] = sample["answer"]
        normalized["problem_idx"] = int(problem_idx)
        normalized_records.append(normalized)

    return normalized_records


def build_aime_prompt(problem: str) -> str:
    return (
        "Please reason step by step, and put your final answer within \\boxed{}.\n"
        "The answer is an integer between 0 and 999 inclusive.\n\n"
        f"{problem}"
    )


def normalize_aime_answer(answer: Optional[str]) -> Optional[str]:
    if answer is None:
        return None

    answer = answer.strip()
    if not re.fullmatch(r"\d+(?:\.\d+)?", answer):
        return None

    if "." not in answer:
        return str(int(answer))

    integer_part, fractional_part = answer.split(".", 1)
    normalized_integer = str(int(integer_part))
    normalized_fraction = fractional_part.rstrip("0")
    if not normalized_fraction:
        return normalized_integer
    return f"{normalized_integer}.{normalized_fraction}"


def extract_all_boxed_contents(text: str) -> List[str]:
    if not text:
        return []
    return re.findall(r"\\boxed\s*\{\s*([^{}]+?)\s*\}", text)


def strip_text_after_thinking(text: str) -> str:
    if not text:
        return ""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    return ""


def extract_last_boxed_answer(text: str) -> Optional[str]:
    for candidate in reversed(extract_all_boxed_contents(text)):
        normalized = normalize_aime_answer(candidate)
        if normalized is not None:
            return normalized
    return None


def extract_forced_answer_continuation(text: str) -> Optional[str]:
    if not text:
        return None

    leading_num = re.match(r"^\s*(\d+(?:\.\d+)?)\s*\}?", text.strip())
    if not leading_num:
        return None

    return normalize_aime_answer(leading_num.group(1))


def load_runtime_config(config_path: str, model_name_override: Optional[str]) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)

    global_config = config.get("global", {})
    model_configs = config.get("models", {})

    model_name = model_name_override or config.get("default_model_name")
    if not model_name:
        raise ValueError(
            "No model name provided. Use --model-name or set default_model_name in the config."
        )

    selected: Dict[str, Any] = {}
    if model_name in model_configs:
        selected = model_configs[model_name]
    else:
        resolved_override = (
            resolve_existing_path(model_name_override)
            if model_name_override
            else None
        )
        if resolved_override is None:
            available = ", ".join(sorted(model_configs))
            raise ValueError(
                f"Unknown model '{model_name}'. Available models: {available}"
            )

    sampling_kwargs = dict(selected.get("sampling_params", {}))
    if "max_tokens" not in sampling_kwargs and "max_tokens" in global_config:
        sampling_kwargs["max_tokens"] = global_config["max_tokens"]

    model_load_path = resolve_model_load_path(
        model_name=model_name,
        local_model_path=selected.get("local_path"),
        local_model_root=selected.get(
            "local_model_root",
            global_config.get("local_model_root"),
        ),
    )

    return {
        "model_name": model_name,
        "model_load_path": model_load_path,
        "gpu_memory_utilization": global_config.get("gpu_memory_utilization", 0.90),
        "tensor_parallel_size": global_config.get("tensor_parallel_size", 1),
        "sampling_kwargs": sampling_kwargs,
        "vllm_config": selected.get("vllm_config", {}),
    }


def resolve_sampling_settings(
    config_path: str,
    model_name: Optional[str],
    decode_mode: str,
    max_tokens: Optional[int],
    temperature: Optional[float],
    top_p: Optional[float],
    top_k: Optional[int],
    min_p: Optional[float],
    gpu_memory_utilization: Optional[float],
    tensor_parallel_size: Optional[int],
) -> Dict[str, Any]:
    runtime = load_runtime_config(config_path, model_name)
    sampling_kwargs = dict(runtime["sampling_kwargs"])

    if decode_mode == "greedy":
        sampling_kwargs.update(
            {
                "temperature": 0.0,
                "top_p": 1.0,
            }
        )
        sampling_kwargs.pop("top_k", None)
        sampling_kwargs.pop("min_p", None)

    if max_tokens is not None:
        sampling_kwargs["max_tokens"] = max_tokens
    if temperature is not None:
        sampling_kwargs["temperature"] = temperature
    if top_p is not None:
        sampling_kwargs["top_p"] = top_p
    if top_k is not None:
        sampling_kwargs["top_k"] = top_k
    if min_p is not None:
        sampling_kwargs["min_p"] = min_p

    runtime["sampling_kwargs"] = sampling_kwargs
    if gpu_memory_utilization is not None:
        runtime["gpu_memory_utilization"] = gpu_memory_utilization
    if tensor_parallel_size is not None:
        runtime["tensor_parallel_size"] = tensor_parallel_size
    runtime["decode_mode"] = decode_mode
    return runtime


def load_solution_map_from_jsonl(path: str, solution_index: int) -> Dict[int, str]:
    solution_map: Dict[int, str] = {}
    loaded = 0
    with_solution = 0

    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue

            item = json.loads(line)
            problem_id = item.get("id", item.get("problem_idx"))
            if problem_id is None:
                continue

            solutions = item.get("solutions", [])
            solution_text = ""
            if solution_index < len(solutions):
                solution_text = (solutions[solution_index].get("markdown") or "").strip()
                if solution_text:
                    with_solution += 1

            solution_map[int(problem_id)] = solution_text
            loaded += 1

    print(
        f"Loaded solutions from {path}: {loaded} items "
        f"(with_solution={with_solution}, without_solution={loaded - with_solution})"
    )
    return solution_map


def extract_reasoning_prefix(source_text: str) -> Tuple[str, bool]:
    if not source_text:
        return "", False
    if "</think>" in source_text:
        return source_text.split("</think>", 1)[0], True
    return source_text, False


def load_solution_map_from_results(path: str, source_field: str) -> Dict[int, str]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    results = data.get("results", [])
    solution_map: Dict[int, str] = {}
    complete_count = 0
    incomplete_count = 0
    missing_problem_idx_count = 0
    missing_source_field_count = 0

    for item in results:
        problem_idx = item.get("problem_idx")
        if problem_idx is None:
            missing_problem_idx_count += 1
            continue

        source_text = item.get(source_field)
        if source_text is None and source_field == "output":
            source_text = item.get("raw_content")
        if source_text is None:
            source_text = ""
            missing_source_field_count += 1

        solution_text, reasoning_complete = extract_reasoning_prefix(source_text)
        solution_map[int(problem_idx)] = solution_text

        if reasoning_complete:
            complete_count += 1
        else:
            incomplete_count += 1

    print(
        f"Loaded solutions from {path} field {source_field}: {len(solution_map)} items "
        f"(complete={complete_count}, incomplete={incomplete_count}, "
        f"missing_problem_idx={missing_problem_idx_count}, "
        f"missing_source_field={missing_source_field_count})"
    )
    return solution_map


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


def build_progressive_solution_prefix_map(
    tokenizer: Any,
    solution_map: Dict[int, str],
    num_parts: int,
) -> Dict[int, List[str]]:
    progressive_map: Dict[int, List[str]] = {}
    for problem_idx, solution_text in solution_map.items():
        progressive_map[int(problem_idx)] = build_cumulative_prefixes_from_solution(
            tokenizer=tokenizer,
            solution_text=(solution_text or "").strip(),
            num_parts=num_parts,
        )
    return progressive_map


def build_progressive_step_payload(
    progressive_solutions: List[str],
    progressive_solution_tokens: List[int],
    *,
    num_progressive_steps: int,
    include_zero_step: bool,
    prepared_includes_zero_step: bool,
    allow_variable_num_progressive_steps: bool = False,
) -> Dict[int, Dict[str, Any]]:
    expected_length = num_progressive_steps + (1 if prepared_includes_zero_step else 0)
    if not allow_variable_num_progressive_steps and len(progressive_solutions) != expected_length:
        raise ValueError(
            f"Prepared progressive solutions length mismatch: got {len(progressive_solutions)}, "
            f"expected {expected_length} (num_progressive_steps={num_progressive_steps}, "
            f"prepared_includes_zero_step={prepared_includes_zero_step})."
        )
    if allow_variable_num_progressive_steps and len(progressive_solutions) < (
        1 if prepared_includes_zero_step else 0
    ):
        raise ValueError(
            "Prepared progressive solutions length mismatch: "
            f"got {len(progressive_solutions)} entries with "
            f"prepared_includes_zero_step={prepared_includes_zero_step}."
        )

    if progressive_solution_tokens and len(progressive_solution_tokens) != len(progressive_solutions):
        raise ValueError(
            "Prepared progressive solution token lengths mismatch: "
            f"got {len(progressive_solution_tokens)} token entries for "
            f"{len(progressive_solutions)} solutions."
        )

    step_payload: Dict[int, Dict[str, Any]] = {}
    start_step_idx = 0 if prepared_includes_zero_step else 1
    for offset, partial_solution in enumerate(progressive_solutions):
        step_idx = start_step_idx + offset
        step_payload[step_idx] = {
            "partial_solution": partial_solution,
            "partial_solution_tokens": (
                progressive_solution_tokens[offset]
                if offset < len(progressive_solution_tokens)
                else None
            ),
        }

    if include_zero_step and 0 not in step_payload:
        step_payload[0] = {
            "partial_solution": "",
            "partial_solution_tokens": 0,
        }

    return {step_idx: step_payload[step_idx] for step_idx in sorted(step_payload)}


def resolve_source_tokenizer_name(
    source_tokenizer_name: Optional[str],
    source_results_path: Optional[str],
    fallback_model_name: Optional[str] = None,
) -> Optional[str]:
    if source_tokenizer_name:
        return source_tokenizer_name

    if source_results_path:
        first_path = source_results_path.split(",")[0].strip()
        if first_path:
            try:
                with open(first_path, "r", encoding="utf-8") as handle:
                    payload = json.load(handle)
                model_name = payload.get("model_name")
                if isinstance(model_name, str) and model_name.strip():
                    return model_name.strip()
            except (OSError, json.JSONDecodeError, AttributeError):
                pass

    return fallback_model_name


def load_prepared_progressive_prefixes(path: str) -> Dict[int, Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    prepared_map: Dict[int, Dict[str, Any]] = {}
    for item in payload.get("prepared_prefixes", []):
        problem_idx = item.get("problem_idx")
        if problem_idx is None:
            continue
        prepared_map[int(problem_idx)] = item
    return prepared_map


def infer_thinking_prefill_style(model_name: str) -> str:
    normalized = (model_name or "").lower()
    normalized_compact = normalized.replace("/", "-")

    for pattern, style in THINKING_PREFILL_STYLE_RULES:
        if pattern in normalized_compact:
            return style

    return "template_unknown"


def infer_reasoning_source_format(model_name: str) -> str:
    prefill_style = infer_thinking_prefill_style(model_name)
    if prefill_style == "gpt_oss":
        return "gpt-oss"
    return "deepseek"


def resolve_source_model_label(
    source_model_label: Optional[str],
    source_results_path: Optional[str],
) -> str:
    if source_model_label:
        return source_model_label
    if source_results_path:
        first_path = source_results_path.split(",")[0].strip()
        if first_path:
            return Path(first_path).parent.parent.name or Path(first_path).stem
    return "source"


def resolve_reasoning_source_format(
    requested_source_format: str,
    source_model_label: Optional[str] = None,
    source_results_path: Optional[str] = None,
) -> str:
    if requested_source_format != "auto":
        return requested_source_format
    inferred_label = resolve_source_model_label(source_model_label, source_results_path)
    return infer_reasoning_source_format(inferred_label)


def build_model_thinking_prefill(
    model_name: str,
    partial_reasoning: str,
    *,
    close_thinking: bool,
    force_answer: bool = False,
) -> str:
    partial_reasoning = (partial_reasoning or "").strip()
    prefill_style = infer_thinking_prefill_style(model_name)
    answer_prefix = "Based on the reasoning so far, the final answer is: \\boxed{"
    prefix = ""

    # Some chat templates already place the assistant inside a reasoning block
    # (DeepSeek R1 distills, Qwen3 Thinking), while others require an explicit
    # <think> prefill (Qwen3 base models, SmolLM3).
    if prefill_style == "template_needs_think":
        prefix += "<think>\n"

    if partial_reasoning:
        prefix += partial_reasoning

    if close_thinking:
        if partial_reasoning:
            prefix += "\n"
        prefix += "</think>\n\n"

    if force_answer:
        prefix += answer_prefix

    return prefix


def validate_thinking_prefill_input(
    model_input: str,
    run_mode: str,
    *,
    forced_answer_prefix: Optional[str] = None,
) -> None:
    last_think_start = model_input.rfind("<think>")
    last_think_end = model_input.rfind("</think>")
    has_think_start = last_think_start != -1
    has_think_end = last_think_end != -1
    reasoning_block_open = has_think_start and last_think_start > last_think_end
    reasoning_block_closed = has_think_start and has_think_end and last_think_end > last_think_start

    if run_mode == "continue":
        if not has_think_start:
            raise ValueError(
                "Continue mode requires the model input to contain the start of reasoning "
                "(missing <think>)."
            )
        if not reasoning_block_open:
            raise ValueError(
                "Continue mode requires the most recent reasoning block to remain open."
            )
        return

    if run_mode == "force_answer":
        if not has_think_start:
            raise ValueError(
                "Force-answer mode requires the model input to contain the start of reasoning "
                "(missing <think>)."
            )
        if not reasoning_block_closed:
            raise ValueError(
                "Force-answer mode requires the most recent reasoning block to be closed."
            )
        if forced_answer_prefix:
            if forced_answer_prefix not in model_input:
                raise ValueError(
                    "Force-answer mode requires the forced-answer prefix after the reasoning block."
                )
            if model_input.rfind("</think>") > model_input.rfind(forced_answer_prefix):
                raise ValueError(
                    "Force-answer mode requires the forced-answer prefix to appear after </think>."
                )


def build_default_output_path(
    model_name: str,
    dataset_name: str,
    stem_suffix: str,
) -> str:
    model_label = get_model_label(model_name)
    dataset_label = normalize_aime_result_label(get_dataset_label(dataset_name))
    output_dir = REASONING_ROOT / "runs" / "aime24-26" / model_label
    output_dir.mkdir(parents=True, exist_ok=True)
    return str(output_dir / f"{model_label}_vllm_{dataset_label}_{stem_suffix}.json")
