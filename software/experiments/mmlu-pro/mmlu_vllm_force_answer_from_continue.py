import argparse
from collections import Counter
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, List

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software.core.aime_vllm_common import (
    count_tokens,
    get_default_config_path,
    resolve_sampling_settings,
    split_text_into_sentences,
    validate_thinking_prefill_input,
)
from software.core.aime_vllm_gpt_oss_common import validate_gpt_oss_reasoning_input
from software.core.mmlu_pro_common import (
    extract_answer,
    extract_reasoning_prefix,
    summarize_records,
    summarize_progressive_records,
)
from software.core.mmlu_pro_gpt_oss_common import (
    FORCE_ANSWER_PREFIX as GPT_OSS_FORCE_ANSWER_PREFIX,
    build_gpt_oss_mmlu_forced_suffix,
)


STANDARD_FORCE_ANSWER_PREFIX = "Based on the reasoning so far, the final answer is ("
RUN_MODE = "force_answer_from_continue"
SEED = 20260429


def count_tokens_batch(tokenizer: object, texts: List[str]) -> List[int]:
    if not texts:
        return []

    counts = [0] * len(texts)
    non_empty_indices = [idx for idx, text in enumerate(texts) if text]
    if not non_empty_indices:
        return counts

    non_empty_texts = [texts[idx] for idx in non_empty_indices]
    try:
        encoded = tokenizer(
            non_empty_texts,
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        input_ids = encoded["input_ids"]
        if input_ids and isinstance(input_ids[0], int):
            input_ids = [input_ids]
        batch_counts = [len(ids) for ids in input_ids]
    except Exception:
        batch_counts = [count_tokens(tokenizer, text) for text in non_empty_texts]

    for idx, token_count in zip(non_empty_indices, batch_counts):
        counts[idx] = token_count
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run force-answer decoding from existing MMLU-Pro continue result files."
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument(
        "--config",
        type=str,
        default=get_default_config_path(),
    )
    parser.add_argument(
        "--decode-mode",
        type=str,
        choices=["config", "greedy"],
        default="config",
    )
    parser.add_argument("--gpu_util", type=float, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--source-results-path", type=str, required=True)
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1,
        help="Number of sampled continuations per prompt (SamplingParams.n).",
    )
    parser.add_argument(
        "--sample-idx-offset",
        type=int,
        default=0,
        help="Added to each emitted sample_idx (useful for chunked sampling runs).",
    )
    parser.add_argument(
        "--receiver-self-force-results-path",
        type=str,
        default=None,
        help=(
            "Path to receiver self progressive-force-answer results JSON. "
            "If omitted, infer from --source-results-path."
        ),
    )
    parser.add_argument("--output-path", type=str, default=None)
    return parser.parse_args()


def infer_max_model_len(llm: object, tokenizer: object) -> int | None:
    llm_engine = getattr(llm, "llm_engine", None)
    model_config = getattr(llm_engine, "model_config", None)
    max_model_len = getattr(model_config, "max_model_len", None)
    if isinstance(max_model_len, int) and max_model_len > 0:
        return max_model_len

    tokenizer_max_length = getattr(tokenizer, "model_max_length", None)
    if isinstance(tokenizer_max_length, int) and 0 < tokenizer_max_length < 1_000_000:
        return tokenizer_max_length

    return None


def infer_source_layout(records: list[dict[str, Any]], model_name: str | None) -> str:
    if not records:
        raise ValueError("Source results file contains no records.")

    first = records[0]
    model_name_lower = (model_name or "").lower()
    source_output = str(first.get("model_output", first.get("output", "")))

    if "gpt-oss" in model_name_lower or "<|channel|>analysis<|message|>" in source_output:
        return "gpt_oss"
    return "standard"


def get_source_io_fields(item: dict[str, Any]) -> tuple[str, str]:
    source_input = item.get("model_input")
    if source_input is None:
        source_input = item.get("input")

    source_output = item.get("model_output")
    if source_output is None:
        source_output = item.get("output")

    if source_input is None or source_output is None:
        raise ValueError(
            "Each source result item must contain readable model_input/model_output text."
        )
    return str(source_input), str(source_output)


def build_standard_force_answer_prompt_with_budget(
    tokenizer: object,
    source_input: str,
    reasoning_text: str,
    *,
    max_input_tokens: int | None,
) -> tuple[str, str, bool, int]:
    prompt_suffix = "</think>\n\n" + STANDARD_FORCE_ANSWER_PREFIX
    fixed_prompt = source_input + prompt_suffix
    fixed_tokens = count_tokens(tokenizer, fixed_prompt)
    if max_input_tokens is not None and fixed_tokens > max_input_tokens:
        raise ValueError(
            "Prompt scaffold already exceeds the input token budget: "
            f"fixed_tokens={fixed_tokens}, max_input_tokens={max_input_tokens}."
        )

    model_input = source_input + reasoning_text + prompt_suffix
    input_tokens = count_tokens(tokenizer, model_input)
    if max_input_tokens is None or input_tokens <= max_input_tokens:
        return model_input, reasoning_text, False, 0

    sentences = split_text_into_sentences(tokenizer, reasoning_text)
    if not sentences:
        return fixed_prompt, "", True, 0

    candidate_reasonings: List[str] = []
    candidate_prompts: List[str] = []
    for keep_count in range(len(sentences) - 1, -1, -1):
        candidate_reasoning = " ".join(sentences[:keep_count]).strip()
        candidate_reasonings.append(candidate_reasoning)
        candidate_prompts.append(source_input + candidate_reasoning + prompt_suffix)

    prompt_token_counts = count_tokens_batch(tokenizer, candidate_prompts)
    for removed_sentences, (candidate_prompt, candidate_reasoning, prompt_tokens) in enumerate(
        zip(candidate_prompts, candidate_reasonings, prompt_token_counts),
        start=1,
    ):
        if prompt_tokens <= max_input_tokens:
            return candidate_prompt, candidate_reasoning, True, removed_sentences

    return fixed_prompt, "", True, len(sentences)


def build_gpt_oss_force_answer_prompt_with_budget(
    tokenizer: object,
    source_input: str,
    reasoning_text: str,
    *,
    max_input_tokens: int | None,
) -> tuple[str, str, bool, int]:
    fixed_prompt = source_input + build_gpt_oss_mmlu_forced_suffix("")
    fixed_tokens = count_tokens(tokenizer, fixed_prompt)
    if max_input_tokens is not None and fixed_tokens > max_input_tokens:
        raise ValueError(
            "Prompt scaffold already exceeds the input token budget: "
            f"fixed_tokens={fixed_tokens}, max_input_tokens={max_input_tokens}."
        )

    model_input = source_input + build_gpt_oss_mmlu_forced_suffix(reasoning_text)
    input_tokens = count_tokens(tokenizer, model_input)
    if max_input_tokens is None or input_tokens <= max_input_tokens:
        return model_input, reasoning_text, False, 0

    sentences = split_text_into_sentences(tokenizer, reasoning_text)
    if not sentences:
        return fixed_prompt, "", True, 0

    candidate_reasonings: List[str] = []
    candidate_prompts: List[str] = []
    for keep_count in range(len(sentences) - 1, -1, -1):
        candidate_reasoning = " ".join(sentences[:keep_count]).strip()
        candidate_reasonings.append(candidate_reasoning)
        candidate_prompts.append(
            source_input + build_gpt_oss_mmlu_forced_suffix(candidate_reasoning)
        )

    prompt_token_counts = count_tokens_batch(tokenizer, candidate_prompts)
    for removed_sentences, (candidate_prompt, candidate_reasoning, prompt_tokens) in enumerate(
        zip(candidate_prompts, candidate_reasonings, prompt_token_counts),
        start=1,
    ):
        if prompt_tokens <= max_input_tokens:
            return candidate_prompt, candidate_reasoning, True, removed_sentences

    return fixed_prompt, "", True, len(sentences)


def build_default_output_path(source_results_path: str) -> str:
    source_path = Path(source_results_path)
    stem = source_path.stem
    if stem.endswith("_results"):
        stem = stem[: -len("_results")]
    if stem.endswith("_force_answer_from_continue"):
        stem = stem[: -len("_force_answer_from_continue")]
    if stem.endswith("_continue"):
        stem = stem[: -len("_continue")]
    return str(
        source_path.with_name(f"{stem}_force_answer_from_continue.json")
    )


def add_sample_suffix(path: str, *, num_samples: int, sample_idx_offset: int) -> str:
    if num_samples == 1 and sample_idx_offset == 0:
        return path
    start_idx = sample_idx_offset + 1
    end_idx = sample_idx_offset + num_samples
    suffix = f"sample{start_idx}" if start_idx == end_idx else f"sample{start_idx}to{end_idx}"
    source_path = Path(path)
    return str(source_path.with_name(f"{source_path.stem}_{suffix}{source_path.suffix}"))


def infer_receiver_self_force_path(source_results_path: str) -> str:
    source_path = Path(source_results_path)
    stem = source_path.stem
    match = re.search(r"(_prefill_progressive\d+)_from_.+_continue(?:_sample\d+(?:to\d+)?)?$", stem)
    if match:
        progressive_tag = match.group(1)
        prefix = stem[: match.start()]
        sample_suffix_match = re.search(r"(_sample\d+(?:to\d+)?)$", stem)
        sample_suffix = sample_suffix_match.group(1) if sample_suffix_match else ""
        return str(
            source_path.with_name(
                f"{prefix}{progressive_tag}_from_{prefix}_force_answer{sample_suffix}.json"
            )
        )
    raise ValueError(
        "Unable to infer receiver self force-answer path from source results path: "
        f"{source_results_path}"
    )


def load_step0_records_from_self_force(
    self_force_path: str,
    continue_question_ids: set[int],
    num_steps: int,
    sample_indices: list[int],
) -> tuple[list[dict[str, Any]], int]:
    with open(self_force_path, "r", encoding="utf-8") as handle:
        self_force_payload = json.load(handle)
    self_force_records = (
        self_force_payload.get("results")
        or self_force_payload.get("records")
        or []
    )
    if not self_force_records:
        raise ValueError(
            f"Self force-answer file has no records: {self_force_path}"
        )

    target_step_idx = int(self_force_payload.get("progressive", {}).get("num_steps") or num_steps)
    step0_records: list[dict[str, Any]] = []
    has_sample_idx = any(each.get("sample_idx") is not None for each in self_force_records)

    if has_sample_idx:
        used_pairs: set[tuple[int, int]] = set()
        expected_pairs = {
            (question_id, sample_idx)
            for question_id in continue_question_ids
            for sample_idx in sample_indices
        }
        seen_pairs: set[tuple[int, int]] = set()

        for each in self_force_records:
            question_id_raw = each.get("question_id")
            sample_idx_raw = each.get("sample_idx")
            step_idx_raw = each.get("step_idx")
            if question_id_raw is None or sample_idx_raw is None:
                continue
            question_id = int(question_id_raw)
            sample_idx = int(sample_idx_raw)
            step_idx = int(step_idx_raw) if step_idx_raw is not None else -1
            if step_idx != target_step_idx:
                continue
            if question_id not in continue_question_ids or sample_idx not in sample_indices:
                continue
            key = (question_id, sample_idx)
            if key in used_pairs:
                raise ValueError(
                    "Duplicate (question_id, sample_idx)="
                    f"{key} in self force-answer file: {self_force_path}"
                )
            used_pairs.add(key)
            seen_pairs.add(key)

            step0_record = dict(each)
            step0_record["run_mode"] = RUN_MODE
            step0_record["step_idx"] = 0
            step0_record["num_steps"] = num_steps
            step0_record["sample_idx"] = sample_idx
            step0_record.setdefault("source_prefill", step0_record.get("full_cot", ""))
            step0_record.setdefault(
                "original_partial_prefill",
                step0_record.get("full_cot", ""),
            )
            step0_record.setdefault("partial_prefill", step0_record.get("full_cot", ""))
            step0_records.append(step0_record)

        missing_pairs = expected_pairs - seen_pairs
        if missing_pairs:
            preview = sorted(missing_pairs)
            preview_text = ", ".join(f"({q}, {s})" for q, s in preview[:10])
            if len(preview) > 10:
                preview_text += ", ..."
            raise ValueError(
                "self force-answer missing final-step (question_id, sample_idx) pairs for step0 merge: "
                f"{preview_text}"
            )
    else:
        used_question_ids: set[int] = set()
        missing_question_ids = set(continue_question_ids)

        for each in self_force_records:
            question_id_raw = each.get("question_id")
            step_idx_raw = each.get("step_idx")
            if question_id_raw is None:
                continue
            question_id = int(question_id_raw)
            step_idx = int(step_idx_raw) if step_idx_raw is not None else -1
            if step_idx != target_step_idx:
                continue
            if question_id not in continue_question_ids:
                continue
            if question_id in used_question_ids:
                raise ValueError(
                    f"Duplicate question_id={question_id} in self force-answer file: {self_force_path}"
                )
            used_question_ids.add(question_id)
            missing_question_ids.discard(question_id)

            for sample_idx in sample_indices:
                step0_record = dict(each)
                step0_record["run_mode"] = RUN_MODE
                step0_record["step_idx"] = 0
                step0_record["num_steps"] = num_steps
                step0_record["sample_idx"] = sample_idx
                step0_record.setdefault("source_prefill", step0_record.get("full_cot", ""))
                step0_record.setdefault(
                    "original_partial_prefill",
                    step0_record.get("full_cot", ""),
                )
                step0_record.setdefault("partial_prefill", step0_record.get("full_cot", ""))
                step0_records.append(step0_record)

        if missing_question_ids:
            preview = sorted(missing_question_ids)
            preview_text = ", ".join(str(each) for each in preview[:10])
            if len(preview) > 10:
                preview_text += ", ..."
            raise ValueError(
                "self force-answer missing final-step question_ids for step0 merge: "
                f"{preview_text}"
            )

    return step0_records, len(self_force_records)


def main() -> None:
    args = parse_args()
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be a positive integer.")
    if args.sample_idx_offset < 0:
        raise ValueError("--sample-idx-offset must be >= 0.")
    start_time = time.time()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    with open(args.source_results_path, "r", encoding="utf-8") as handle:
        source_payload = json.load(handle)

    source_records = source_payload.get("results") or source_payload.get("records") or []
    resolved_model_name = args.model or source_payload.get("model_name")
    if not resolved_model_name:
        raise ValueError(
            "Unable to resolve model name. Pass --model or include model_name in the source results."
        )

    source_layout = infer_source_layout(source_records, resolved_model_name)
    runtime = resolve_sampling_settings(
        config_path=args.config,
        model_name=resolved_model_name,
        decode_mode=args.decode_mode,
        max_tokens=args.max_tokens,
        gpu_memory_utilization=args.gpu_util,
        tensor_parallel_size=args.tensor_parallel_size,
        temperature=None,
        top_p=None,
        top_k=None,
        min_p=None,
    )

    tokenizer = AutoTokenizer.from_pretrained(runtime["model_load_path"])
    llm = LLM(
        model=runtime["model_load_path"],
        tensor_parallel_size=runtime["tensor_parallel_size"],
        gpu_memory_utilization=runtime["gpu_memory_utilization"],
        language_model_only=True,
        enable_prefix_caching=args.enable_prefix_caching,
    )
    sampling_kwargs = dict(runtime["sampling_kwargs"])
    sampling_kwargs["n"] = args.num_samples
    sampling_params = SamplingParams(**sampling_kwargs)

    max_model_len = infer_max_model_len(llm, tokenizer)
    max_input_tokens = None
    if max_model_len is not None:
        max_input_tokens = max_model_len - runtime["sampling_kwargs"].get("max_tokens", 0)
        if max_input_tokens <= 0:
            raise ValueError(
                f"Invalid token budget: max_model_len={max_model_len}, "
                f"generation_max_tokens={runtime['sampling_kwargs'].get('max_tokens', 0)}."
            )

    prompts = []
    metadata = []
    truncated_prompt_count = 0

    for item in source_records:
        question_id = item.get("question_id")
        if question_id is None:
            raise ValueError("Each source result item must contain question_id.")

        source_input, source_output = get_source_io_fields(item)
        reasoning_text, _ = extract_reasoning_prefix(source_output)

        if source_layout == "gpt_oss":
            (
                force_answer_prompt,
                force_answer_prefill,
                prompt_was_truncated,
                removed_sentences,
            ) = build_gpt_oss_force_answer_prompt_with_budget(
                tokenizer,
                source_input,
                reasoning_text,
                max_input_tokens=max_input_tokens,
            )
            validate_gpt_oss_reasoning_input(
                force_answer_prompt,
                "force_answer",
                require_forced_answer_prefix=GPT_OSS_FORCE_ANSWER_PREFIX,
            )
        else:
            (
                force_answer_prompt,
                force_answer_prefill,
                prompt_was_truncated,
                removed_sentences,
            ) = build_standard_force_answer_prompt_with_budget(
                tokenizer,
                source_input,
                reasoning_text,
                max_input_tokens=max_input_tokens,
            )
            validate_thinking_prefill_input(
                force_answer_prompt,
                "force_answer",
                forced_answer_prefix=STANDARD_FORCE_ANSWER_PREFIX,
            )

        if prompt_was_truncated:
            truncated_prompt_count += 1

        prompts.append(force_answer_prompt)
        metadata.append(
            {
                "question_id": int(question_id),
                "category": item.get("category"),
                "answer": item.get("answer"),
                "answer_index": item.get("answer_index"),
                "answer_choices": item.get("answer_choices"),
                "model_input": source_input,
                "model_output": source_output,
                "full_cot": reasoning_text,
                "force_answer_input": force_answer_prompt,
                "force_answer_prefill": force_answer_prefill,
                "force_answer_prefill_truncated": prompt_was_truncated,
                "force_answer_removed_sentences": removed_sentences,
                "step_idx": item.get("step_idx"),
                "num_steps": item.get("num_steps"),
                "source_prefill": item.get("source_prefill"),
                "original_partial_prefill": item.get("original_partial_prefill"),
                "partial_prefill": item.get("partial_prefill"),
                "source_sample_idx": item.get("sample_idx"),
            }
        )

    outputs = llm.generate(prompts, sampling_params=sampling_params)

    records = []
    correct = 0
    for output_object, item_meta in zip(outputs, metadata):
        for sample_pos, sample_output in enumerate(output_object.outputs):
            source_sample_idx = item_meta.get("source_sample_idx")
            if args.num_samples == 1 and source_sample_idx is not None:
                sample_idx = int(source_sample_idx)
            else:
                sample_idx = args.sample_idx_offset + sample_pos + 1
            force_answer_output = sample_output.text
            visible_output = force_answer_output.strip()
            prediction = extract_answer(visible_output)
            is_correct = prediction == item_meta["answer"]
            correct += int(is_correct)

            records.append(
                {
                    "question_id": item_meta["question_id"],
                    "category": item_meta["category"],
                    "run_mode": RUN_MODE,
                    "sample_idx": sample_idx,
                    "model_input": item_meta["model_input"],
                    "model_output": item_meta["model_output"],
                    "full_cot": item_meta["full_cot"],
                    "full_cot_tokens": count_tokens(tokenizer, item_meta["full_cot"]),
                    "force_answer_input": item_meta["force_answer_input"],
                    "force_answer_output": force_answer_output,
                    "force_answer_prefill": item_meta["force_answer_prefill"],
                    "force_answer_prefill_tokens": count_tokens(
                        tokenizer, item_meta["force_answer_prefill"]
                    ),
                    "force_answer_prefill_truncated": item_meta["force_answer_prefill_truncated"],
                    "force_answer_removed_sentences": item_meta["force_answer_removed_sentences"],
                    "step_idx": item_meta["step_idx"],
                    "num_steps": item_meta["num_steps"],
                    "source_prefill": item_meta["source_prefill"],
                    "original_partial_prefill": item_meta["original_partial_prefill"],
                    "partial_prefill": item_meta["partial_prefill"],
                    "visible_output": visible_output,
                    "pred": prediction,
                    "answer": item_meta["answer"],
                    "answer_index": item_meta["answer_index"],
                    "answer_choices": item_meta["answer_choices"],
                    "first_pass_input_tokens": count_tokens(tokenizer, item_meta["model_input"]),
                    "first_pass_output_tokens": count_tokens(tokenizer, item_meta["model_output"]),
                    "force_answer_input_tokens": count_tokens(
                        tokenizer, item_meta["force_answer_input"]
                    ),
                    "force_answer_output_tokens": count_tokens(tokenizer, force_answer_output),
                    "input_tokens": count_tokens(tokenizer, item_meta["model_input"])
                    + count_tokens(tokenizer, item_meta["force_answer_input"]),
                    "output_tokens": count_tokens(tokenizer, item_meta["model_output"])
                    + count_tokens(tokenizer, force_answer_output),
                    "extraction_failed": prediction is None,
                    "scored_correct": is_correct if prediction is not None else False,
                }
            )

    elapsed_seconds = time.time() - start_time

    source_progressive = source_payload.get("progressive", {})
    num_steps = source_progressive.get("num_steps")
    if not isinstance(num_steps, int) or num_steps <= 0:
        observed_step_indices = {
            each.get("step_idx")
            for each in records
            if isinstance(each.get("step_idx"), int) and each.get("step_idx") > 0
        }
        num_steps = max(observed_step_indices) if observed_step_indices else 0

    receiver_self_force_path = (
        args.receiver_self_force_results_path
        or infer_receiver_self_force_path(args.source_results_path)
    )
    if not Path(receiver_self_force_path).is_file():
        raise FileNotFoundError(
            "Missing receiver self force-answer results file for step0 merge: "
            f"{receiver_self_force_path}"
        )
    continue_question_ids = {int(each["question_id"]) for each in records}
    sample_indices = sorted(
        {
            int(each["sample_idx"])
            for each in records
            if each.get("sample_idx") is not None
        }
    ) or [args.sample_idx_offset + 1]
    step0_records, self_force_total = load_step0_records_from_self_force(
        receiver_self_force_path,
        continue_question_ids=continue_question_ids,
        num_steps=num_steps,
        sample_indices=sample_indices,
    )
    records = step0_records + records

    has_zero_step = any(each.get("step_idx") == 0 for each in records)

    correct = sum(1 for each in records if each["scored_correct"])
    sample_level_total = len(records)
    sample_level_accuracy = correct / sample_level_total if sample_level_total else 0.0
    sample_level_extraction_failed = sum(1 for each in records if each["extraction_failed"])

    question_ids = {int(each["question_id"]) for each in records}
    majority_grouped: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for each in records:
        step_idx = int(each.get("step_idx", 0) or 0)
        majority_grouped.setdefault((int(each["question_id"]), step_idx), []).append(each)

    rng = random.Random(SEED)
    majority_records = []
    majority_vote_results = []
    for (question_id, step_idx), grouped_items in sorted(majority_grouped.items()):
        predictions = [item.get("pred") for item in grouped_items]
        valid_predictions = [pred for pred in predictions if pred not in (None, "")]
        counts = Counter(valid_predictions)
        vote_count = max(counts.values()) if counts else 0
        tied = [answer for answer, count in counts.items() if count == vote_count]
        majority_prediction = rng.choice(tied) if tied else None

        majority_record = dict(grouped_items[0])
        majority_record["sample_idx"] = None
        majority_record["pred"] = majority_prediction
        majority_record["extraction_failed"] = majority_prediction is None
        majority_record["scored_correct"] = majority_prediction == majority_record["answer"]
        majority_record["majority_vote_count"] = vote_count
        majority_record["num_samples"] = len(grouped_items)
        majority_record["is_tie"] = len(tied) > 1
        majority_records.append(majority_record)

        majority_vote_results.append(
            {
                "question_id": question_id,
                "category": grouped_items[0].get("category"),
                "step_idx": step_idx,
                "num_steps": grouped_items[0].get("num_steps"),
                "answer": grouped_items[0].get("answer"),
                "majority_pred": majority_prediction,
                "majority_scored_correct": majority_record["scored_correct"],
                "majority_extraction_failed": majority_record["extraction_failed"],
                "majority_vote_count": vote_count,
                "num_samples": len(grouped_items),
                "is_tie": len(tied) > 1,
            }
        )

    majority_summary = summarize_records(majority_records)
    majority_progressive_summary = None
    if num_steps > 1 or has_zero_step:
        majority_progressive_summary = summarize_progressive_records(
            majority_records,
            num_steps,
            expected_total_per_step=len(question_ids),
        )

    sample_level_progressive_summary = None
    if num_steps > 1 or has_zero_step:
        sample_level_progressive_summary = summarize_progressive_records(
            records,
            num_steps,
            expected_total_per_step=len(question_ids) * len(sample_indices),
        )

    output_path = args.output_path or add_sample_suffix(
        build_default_output_path(args.source_results_path),
        num_samples=args.num_samples,
        sample_idx_offset=args.sample_idx_offset,
    )
    with open(output_path, "w", encoding="utf-8") as handle:
        output_payload = {
            "model_name": runtime["model_name"],
            "run_mode": RUN_MODE,
            "aggregation": "majority_vote",
            "majority_vote_tie_breaker": f"random_seed_{SEED}",
            "source_results_path": args.source_results_path,
            "source_layout": source_layout,
            "decode_mode": args.decode_mode,
            "sampling_params": sampling_kwargs,
            "num_samples": args.num_samples,
            "sample_idx_offset": args.sample_idx_offset,
            "max_model_len": max_model_len,
            "max_input_tokens": max_input_tokens,
            "accuracy": majority_summary["accuracy"],
            "num_correct": majority_summary["corr"],
            "num_total": majority_summary["total"],
            "extraction_failed": majority_summary["extraction_failed"],
            "sample_level_accuracy": sample_level_accuracy,
            "sample_level_num_correct": correct,
            "sample_level_num_total": sample_level_total,
            "sample_level_extraction_failed": sample_level_extraction_failed,
            "elapsed_seconds": elapsed_seconds,
            "num_truncated_prompts": truncated_prompt_count,
            "receiver_self_force_results_path": receiver_self_force_path,
            "num_step0_records": len(step0_records),
            "num_self_force_records": self_force_total,
            "majority_vote_results": majority_vote_results,
            "results": records,
        }
        if majority_progressive_summary is not None:
            output_payload["progressive"] = majority_progressive_summary
            output_payload["accuracy_by_step"] = majority_progressive_summary["accuracy_by_step"]
            output_payload["num_correct_by_step"] = majority_progressive_summary["num_correct_by_step"]
            output_payload["num_total_by_step"] = majority_progressive_summary["num_total_by_step"]
        if sample_level_progressive_summary is not None:
            output_payload["sample_level_progressive"] = sample_level_progressive_summary
            output_payload["sample_level_accuracy_by_step"] = sample_level_progressive_summary["accuracy_by_step"]
            output_payload["sample_level_num_correct_by_step"] = sample_level_progressive_summary["num_correct_by_step"]
            output_payload["sample_level_num_total_by_step"] = sample_level_progressive_summary["num_total_by_step"]

        json.dump(
            output_payload,
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Majority correct: {majority_summary['corr']}/{majority_summary['total']}")
    print(f"Majority accuracy: {majority_summary['accuracy']:.4f}")
    print(f"Sample-level correct: {correct}/{sample_level_total}")
    print(f"Sample-level accuracy: {sample_level_accuracy:.4f}")
    if majority_progressive_summary is not None:
        print("Majority accuracy by step:")
        for step_name, step_accuracy in majority_progressive_summary["accuracy_by_step"].items():
            step_correct = majority_progressive_summary["num_correct_by_step"][step_name]
            step_total = majority_progressive_summary["num_total_by_step"][step_name]
            print(f"  {step_name}: {step_correct}/{step_total} = {step_accuracy:.4f}")
    print(f"Elapsed: {elapsed_seconds:.2f}s")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
