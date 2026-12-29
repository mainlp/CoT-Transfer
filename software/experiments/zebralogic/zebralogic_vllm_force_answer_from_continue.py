import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import transformers
from vllm import LLM, SamplingParams

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software.core.aime_vllm_common import (
    build_model_thinking_prefill,
    build_timing_metadata,
    count_tokens,
    extract_reasoning_prefix,
    get_default_config_path,
    infer_reasoning_source_format,
    resolve_sampling_settings,
    split_text_into_sentences,
    validate_thinking_prefill_input,
)
from software.core.aime_vllm_gpt_oss_common import (
    GPT_OSS_ANALYSIS_MARKER,
    GPT_OSS_FINAL_BRIDGE_MARKER,
    extract_gpt_oss_analysis_prefix,
    validate_gpt_oss_reasoning_input,
)
from software.core.zebralogic_common import (
    DEFAULT_DATASET_CONFIG,
    DEFAULT_DATASET_NAME,
    aggregate_metrics,
    build_empty_size_metrics,
    build_solution_table_from_solution,
    extract_prediction_table,
    format_size_summary,
    load_private_solutions,
    save_res,
    save_run_summary,
    score_prediction,
)

RUN_MODE = "force_answer_from_continue"
FORCED_ANSWER_PREFIX = "Based on the reasoning so far, the final answer is"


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
        description=(
            "Run Zebralogic force-answer decoding from progressive continue results."
        )
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--config", type=str, default=get_default_config_path())
    parser.add_argument(
        "--decode-mode",
        type=str,
        choices=["config", "greedy"],
        default="config",
    )
    parser.add_argument("--private_split", type=str, default="test")
    parser.add_argument("--private-dataset-path", type=str, default=None)
    parser.add_argument("--gpu_util", "-gu", type=str, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--min_p", type=float, default=None)
    parser.add_argument(
        "--force-answer-max-tokens",
        type=int,
        default=2048,
        help="Force-answer generation max tokens.",
    )
    parser.add_argument("--source-results-path", type=str, required=True)
    parser.add_argument(
        "--source-field",
        type=str,
        default="continued_reasoning",
        help="Field in continue records used as reasoning source.",
    )
    parser.add_argument(
        "--source-format",
        type=str,
        choices=["auto", "deepseek", "gpt-oss"],
        default="auto",
    )
    parser.add_argument("--source-model-label", type=str, default=None)
    parser.add_argument(
        "--receiver-force-full-results-path",
        type=str,
        default=None,
        help=(
            "Path to receiver self force-from-full results JSON for step0 merge. "
            "If omitted, infer from --source-results-path."
        ),
    )
    parser.add_argument("--reasoning_effort", type=str, default="medium")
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
        "--inherit-sample-idx-from-source",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Reuse each source record's sample_idx in the output records. "
            "Only valid with --num-samples=1."
        ),
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--output-path", type=str, default=None)
    parser.add_argument("--summary-output-path", type=str, default=None)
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


def load_source_payload(path: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("records") or []
    if not isinstance(records, list) or not records:
        raise ValueError(f"Source results have no records: {path}")
    return payload, records


def resolve_target_model_name(args: argparse.Namespace, payload: Dict[str, Any]) -> str:
    if args.model:
        return args.model
    model_name = payload.get("model_name")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("--model is required when source payload has no model_name.")
    return model_name


def build_default_output_paths(source_results_path: str) -> Tuple[str, str]:
    source_path = Path(source_results_path)
    stem = source_path.stem
    stem = stem.replace(
        "_progressive_prefill_continue_",
        "_progressive_prefill_force_answer_from_continue_",
    )
    if stem.endswith("_continue"):
        stem = stem[: -len("_continue")]
    output_path = source_path.with_name(f"{stem}.json")

    summary_stem = stem
    if summary_stem.endswith("_summary"):
        summary_stem = summary_stem[: -len("_summary")]
    summary_path = source_path.with_name(f"{summary_stem}_summary.txt")
    return str(output_path), str(summary_path)


def infer_receiver_force_from_full_path(source_results_path: str) -> str:
    source_path = Path(source_results_path)
    stem = source_path.stem
    sample_suffix_match = re.search(r"_(sample\d+(?:to\d+)?)$", stem)
    sample_suffix = sample_suffix_match.group(1) if sample_suffix_match else None

    if sample_suffix:
        stem = stem[: -(len(sample_suffix) + 1)]

    marker = "_vllm_zebralogic_progressive_prefill_continue_from_"
    receiver_stem, separator, provider_suffix = stem.partition(marker)
    if not separator:
        marker = "_vllm_zebralogic_progressive_prefill_force_answer_from_continue_from_"
        receiver_stem, separator, provider_suffix = stem.partition(marker)
    if not separator:
        raise ValueError(
            "Cannot infer receiver self force-from-full path from source results path: "
            f"{source_results_path}"
        )

    selected_sizes_marker = "_selected_sizes_"
    selected_sizes_pos = provider_suffix.find(selected_sizes_marker)
    selected_sizes_suffix = (
        provider_suffix[selected_sizes_pos:] if selected_sizes_pos >= 0 else ""
    )
    base = (
        f"{receiver_stem}_vllm_zebralogic_prefill_from_full_force_answer"
        f"{selected_sizes_suffix}"
    )

    if sample_suffix:
        return str(source_path.with_name(f"{base}_{sample_suffix}.json"))
    return str(source_path.with_name(f"{base}.json"))


def load_step0_records_from_force_full(
    force_full_path: str,
    continue_puzzle_ids: set[str],
    num_steps: int,
    sample_indices: list[int],
) -> tuple[list[dict[str, Any]], int]:
    with open(force_full_path, "r", encoding="utf-8") as handle:
        force_full_payload = json.load(handle)
    force_full_records = (
        force_full_payload.get("records")
        or force_full_payload.get("results")
        or []
    )
    if not force_full_records:
        raise ValueError(f"Force-from-full file has no records: {force_full_path}")

    step0_records: list[dict[str, Any]] = []
    has_sample_idx = any(each.get("sample_idx") is not None for each in force_full_records)

    if has_sample_idx:
        used_pairs: set[tuple[str, int]] = set()
        expected_pairs = {
            (puzzle_id, sample_idx)
            for puzzle_id in continue_puzzle_ids
            for sample_idx in sample_indices
        }
        seen_pairs: set[tuple[str, int]] = set()

        for each in force_full_records:
            puzzle_id_raw = each.get("id")
            sample_idx_raw = each.get("sample_idx")
            if puzzle_id_raw is None or sample_idx_raw is None:
                continue
            puzzle_id = str(puzzle_id_raw)
            sample_idx = int(sample_idx_raw)
            if puzzle_id not in continue_puzzle_ids or sample_idx not in sample_indices:
                continue
            key = (puzzle_id, sample_idx)
            if key in used_pairs:
                raise ValueError(
                    "Duplicate (id, sample_idx)="
                    f"{key} in force-from-full file: {force_full_path}"
                )
            used_pairs.add(key)
            seen_pairs.add(key)

            step0_record = dict(each)
            step0_record["run_mode"] = RUN_MODE
            step0_record["step_idx"] = 0
            step0_record["num_steps"] = num_steps
            step0_record["sample_idx"] = sample_idx
            step0_records.append(step0_record)

        missing_pairs = expected_pairs - seen_pairs
        if missing_pairs:
            preview = sorted(missing_pairs)
            preview_text = ", ".join(f"({pid}, {s})" for pid, s in preview[:10])
            if len(preview) > 10:
                preview_text += ", ..."
            raise ValueError(
                "force-from-full missing (id, sample_idx) pairs for step0 merge: "
                f"{preview_text}"
            )
    else:
        seen_ids: set[str] = set()
        missing_ids = set(continue_puzzle_ids)

        for each in force_full_records:
            puzzle_id_raw = each.get("id")
            if puzzle_id_raw is None:
                continue
            puzzle_id = str(puzzle_id_raw)
            if puzzle_id not in continue_puzzle_ids:
                continue
            if puzzle_id in seen_ids:
                raise ValueError(
                    f"Duplicate id={puzzle_id} in force-from-full file: {force_full_path}"
                )
            seen_ids.add(puzzle_id)
            missing_ids.discard(puzzle_id)

            for sample_idx in sample_indices:
                step0_record = dict(each)
                step0_record["run_mode"] = RUN_MODE
                step0_record["step_idx"] = 0
                step0_record["num_steps"] = num_steps
                step0_record["sample_idx"] = sample_idx
                step0_records.append(step0_record)

        if missing_ids:
            preview = sorted(missing_ids)
            preview_text = ", ".join(preview[:10])
            if len(preview) > 10:
                preview_text += ", ..."
            raise ValueError(
                "force-from-full missing puzzle ids for step0 merge: "
                f"{preview_text}"
            )

    return step0_records, len(force_full_records)


def summarize_progressive_records(
    records: List[Dict[str, Any]],
    num_steps: int,
) -> Dict[str, Any] | None:
    if num_steps <= 1:
        return None

    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for each in records:
        grouped.setdefault(int(each.get("step_idx", 1)), []).append(each)

    puzzle_acc_by_step: Dict[str, float] = {}
    cell_acc_by_step: Dict[str, float] = {}
    num_solved_by_step: Dict[str, int] = {}
    parse_failed_by_step: Dict[str, int] = {}

    totals_by_step: Dict[str, int] = {}
    for step_idx in range(1, num_steps + 1):
        step_key = f"step_{step_idx}"
        step_records = grouped.get(step_idx, [])
        total = len(step_records)
        solved = sum(1 for each in step_records if each.get("solved"))
        parse_failed = sum(1 for each in step_records if each.get("parse_failed"))
        correct_cells = sum(int(each.get("correct_cells", 0)) for each in step_records)
        total_cells = sum(int(each.get("total_cells", 0)) for each in step_records)
        puzzle_acc_by_step[step_key] = solved / total if total else 0.0
        cell_acc_by_step[step_key] = correct_cells / total_cells if total_cells else 0.0
        num_solved_by_step[step_key] = solved
        parse_failed_by_step[step_key] = parse_failed
        totals_by_step[step_key] = total

    return {
        "num_steps": num_steps,
        "num_total_per_step": max(totals_by_step.values(), default=0),
        "num_total_by_step": totals_by_step,
        "puzzle_acc_by_step": puzzle_acc_by_step,
        "cell_acc_by_step": cell_acc_by_step,
        "num_solved_by_step": num_solved_by_step,
        "parse_failed_by_step": parse_failed_by_step,
    }


def extract_reasoning_text(raw_text: str, source_format: str) -> str:
    if source_format == "gpt-oss":
        reasoning, _ = extract_gpt_oss_analysis_prefix(raw_text)
    else:
        reasoning, _ = extract_reasoning_prefix(raw_text)
    return (reasoning or "").strip()


def resolve_continue_reasoning_source_format(
    requested_source_format: str,
    *,
    target_model_name: str,
    source_model_label: str | None,
    source_results_path: str,
) -> str:
    if requested_source_format != "auto":
        return requested_source_format

    # For force_answer_from_continue, the source text is the receiver's
    # continuation output, even when the progressive prefix provider was a
    # different model.  Therefore auto-detect from the target/receiver model.
    return infer_reasoning_source_format(target_model_name)


def build_force_answer_prompt_from_continue_with_budget(
    tokenizer: object,
    continue_input: str,
    continued_reasoning: str,
    *,
    model_name: str,
    max_input_tokens: int | None,
) -> tuple[str, str, int, int, bool]:
    forced_suffix = (
        build_model_thinking_prefill(
            model_name=model_name,
            partial_reasoning="",
            close_thinking=True,
            force_answer=False,
        )
        + FORCED_ANSWER_PREFIX
    )

    fixed_prompt = continue_input + forced_suffix
    fixed_tokens = count_tokens(tokenizer, fixed_prompt)
    if max_input_tokens is not None and fixed_tokens > max_input_tokens:
        raise ValueError(
            "Prompt scaffold already exceeds the input token budget: "
            f"fixed_tokens={fixed_tokens}, max_input_tokens={max_input_tokens}."
        )

    prompt = continue_input + continued_reasoning + forced_suffix
    validate_thinking_prefill_input(
        prompt,
        "force_answer",
        forced_answer_prefix=FORCED_ANSWER_PREFIX,
    )
    prompt_tokens = count_tokens(tokenizer, prompt)
    if max_input_tokens is None or prompt_tokens <= max_input_tokens:
        return prompt, continued_reasoning, prompt_tokens, 0, False

    sentences = split_text_into_sentences(tokenizer, continued_reasoning)
    if not sentences:
        validate_thinking_prefill_input(
            fixed_prompt,
            "force_answer",
            forced_answer_prefix=FORCED_ANSWER_PREFIX,
        )
        return fixed_prompt, "", fixed_tokens, 0, True

    original_reasoning_tokens = count_tokens(tokenizer, continued_reasoning)
    candidate_reasonings: List[str] = []
    candidate_prompts: List[str] = []
    for keep_count in range(len(sentences) - 1, -1, -1):
        candidate_reasoning = " ".join(sentences[:keep_count]).strip()
        prompt = continue_input + candidate_reasoning + forced_suffix
        validate_thinking_prefill_input(
            prompt,
            "force_answer",
            forced_answer_prefix=FORCED_ANSWER_PREFIX,
        )
        candidate_reasonings.append(candidate_reasoning)
        candidate_prompts.append(prompt)

    prompt_token_counts = count_tokens_batch(tokenizer, candidate_prompts)
    reasoning_token_counts = count_tokens_batch(tokenizer, candidate_reasonings)
    for prompt, candidate_reasoning, prompt_tokens, candidate_reasoning_tokens in zip(
        candidate_prompts,
        candidate_reasonings,
        prompt_token_counts,
        reasoning_token_counts,
    ):
        if prompt_tokens <= max_input_tokens:
            trimmed_tokens = (
                original_reasoning_tokens - candidate_reasoning_tokens
            )
            return prompt, candidate_reasoning, prompt_tokens, trimmed_tokens, True

    validate_thinking_prefill_input(
        fixed_prompt,
        "force_answer",
        forced_answer_prefix=FORCED_ANSWER_PREFIX,
    )
    return fixed_prompt, "", fixed_tokens, original_reasoning_tokens, True


def build_gpt_oss_force_answer_from_continue_with_budget(
    tokenizer: object,
    continue_input: str,
    continued_reasoning: str,
    *,
    max_input_tokens: int | None,
) -> tuple[str, str, int, int, bool]:
    fixed_prompt = continue_input + GPT_OSS_FINAL_BRIDGE_MARKER + FORCED_ANSWER_PREFIX
    validate_gpt_oss_reasoning_input(
        fixed_prompt,
        "force_answer",
        require_forced_answer_prefix=FORCED_ANSWER_PREFIX,
    )
    fixed_tokens = count_tokens(tokenizer, fixed_prompt)
    if max_input_tokens is not None and fixed_tokens > max_input_tokens:
        raise ValueError(
            "Prompt scaffold already exceeds the input token budget: "
            f"fixed_tokens={fixed_tokens}, max_input_tokens={max_input_tokens}."
        )

    prompt = (
        continue_input
        + continued_reasoning
        + GPT_OSS_FINAL_BRIDGE_MARKER
        + FORCED_ANSWER_PREFIX
    )
    validate_gpt_oss_reasoning_input(
        prompt,
        "force_answer",
        require_forced_answer_prefix=FORCED_ANSWER_PREFIX,
    )
    prompt_tokens = count_tokens(tokenizer, prompt)
    if max_input_tokens is None or prompt_tokens <= max_input_tokens:
        return prompt, continued_reasoning, prompt_tokens, 0, False

    sentences = split_text_into_sentences(tokenizer, continued_reasoning)
    if not sentences:
        return fixed_prompt, "", fixed_tokens, 0, True

    original_reasoning_tokens = count_tokens(tokenizer, continued_reasoning)
    candidate_reasonings: List[str] = []
    candidate_prompts: List[str] = []
    for keep_count in range(len(sentences) - 1, -1, -1):
        candidate_reasoning = " ".join(sentences[:keep_count]).strip()
        prompt = (
            continue_input
            + candidate_reasoning
            + GPT_OSS_FINAL_BRIDGE_MARKER
            + FORCED_ANSWER_PREFIX
        )
        validate_gpt_oss_reasoning_input(
            prompt,
            "force_answer",
            require_forced_answer_prefix=FORCED_ANSWER_PREFIX,
        )
        candidate_reasonings.append(candidate_reasoning)
        candidate_prompts.append(prompt)

    prompt_token_counts = count_tokens_batch(tokenizer, candidate_prompts)
    reasoning_token_counts = count_tokens_batch(tokenizer, candidate_reasonings)
    for prompt, candidate_reasoning, prompt_tokens, candidate_reasoning_tokens in zip(
        candidate_prompts,
        candidate_reasonings,
        prompt_token_counts,
        reasoning_token_counts,
    ):
        if prompt_tokens <= max_input_tokens:
            trimmed_tokens = (
                original_reasoning_tokens - candidate_reasoning_tokens
            )
            return prompt, candidate_reasoning, prompt_tokens, trimmed_tokens, True

    return fixed_prompt, "", fixed_tokens, original_reasoning_tokens, True


def main() -> None:
    args = parse_args()
    if args.force_answer_max_tokens <= 0:
        raise ValueError("--force-answer-max-tokens must be a positive integer.")
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be a positive integer.")
    if args.sample_idx_offset < 0:
        raise ValueError("--sample-idx-offset must be >= 0.")
    if args.inherit_sample_idx_from_source and args.num_samples != 1:
        raise ValueError(
            "--inherit-sample-idx-from-source requires --num-samples=1."
        )
    if args.gpu_memory_utilization is None and args.gpu_util is not None:
        args.gpu_memory_utilization = float(args.gpu_util)

    source_payload, source_records = load_source_payload(args.source_results_path)
    model_name = resolve_target_model_name(args, source_payload)

    if not args.source_model_label:
        args.source_model_label = source_payload.get("source_model_label")

    source_format = resolve_continue_reasoning_source_format(
        args.source_format,
        target_model_name=model_name,
        source_model_label=args.source_model_label,
        source_results_path=args.source_results_path,
    )

    runtime = resolve_sampling_settings(
        config_path=args.config,
        model_name=model_name,
        decode_mode=args.decode_mode,
        max_tokens=args.force_answer_max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
    )

    is_target_gpt_oss = "gpt-oss" in runtime["model_name"].lower()

    llm = LLM(
        model=runtime["model_load_path"],
        gpu_memory_utilization=runtime["gpu_memory_utilization"],
        tensor_parallel_size=runtime["tensor_parallel_size"],
        enable_prefix_caching=args.enable_prefix_caching,
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(runtime["model_load_path"])

    sampling_kwargs = dict(runtime["sampling_kwargs"])
    sampling_kwargs["n"] = args.num_samples
    if is_target_gpt_oss:
        from openai_harmony import (
            HarmonyEncodingName,
            ReasoningEffort,
            SystemContent,
            load_harmony_encoding,
        )

        effort_key = args.reasoning_effort.strip().lower()
        effort_map = {
            "low": ReasoningEffort.LOW,
            "medium": ReasoningEffort.MEDIUM,
            "high": ReasoningEffort.HIGH,
        }
        if effort_key not in effort_map:
            raise ValueError(
                f"Invalid --reasoning_effort={args.reasoning_effort!r}. "
                "Use one of: low, medium, high."
            )
        encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
        stop_token_ids = encoding.stop_tokens_for_assistant_actions()
        _system_message = SystemContent.new().with_reasoning_effort(effort_map[effort_key])
        sampling_params = SamplingParams(
            stop_token_ids=stop_token_ids,
            **sampling_kwargs,
        )
    else:
        encoding = None
        sampling_params = SamplingParams(**sampling_kwargs)

    max_model_len = infer_max_model_len(llm, tokenizer)
    max_force_answer_input_tokens = None
    if max_model_len is not None:
        max_force_answer_input_tokens = max(
            max_model_len - sampling_params.max_tokens,
            0,
        )
        if max_force_answer_input_tokens <= 0:
            raise ValueError(
                "Invalid token budget for force-answer prompts: "
                f"max_model_len={max_model_len}, "
                f"generation_max_tokens={sampling_params.max_tokens}."
            )

    private_solutions = load_private_solutions(
        args.private_split,
        dataset_path=args.private_dataset_path,
    )

    prompt_payloads: List[Any] = []
    prompt_meta: List[Dict[str, Any]] = []
    skipped_force_answer_count = 0
    skipped_force_answer_due_to_context_count = 0
    total_trimmed_reasoning_tokens = 0
    truncation_count = 0

    for index, item in enumerate(source_records):
        puzzle_id = item.get("id")
        if puzzle_id is None:
            raise ValueError(f"Missing id in source record index={index}")
        puzzle_id = str(puzzle_id)

        continue_input = item.get("continue_input") or item.get("input")
        if not isinstance(continue_input, str):
            raise ValueError(
                f"Source record id={puzzle_id} must contain continue_input or input."
            )

        source_text = item.get(args.source_field)
        if source_text is None and args.source_field == "continued_reasoning":
            source_text = item.get("continue_output")
        if source_text is None and args.source_field == "continue_output":
            source_text = item.get("continued_reasoning")
        if source_text is None:
            source_text = item.get("continued_reasoning")
        if source_text is None:
            source_text = item.get("continue_output")
        if source_text is None:
            source_text = item.get("model_output")
        source_text = str(source_text or "")

        source_reasoning = extract_reasoning_text(source_text, source_format)

        if is_target_gpt_oss:
            (
                force_answer_prompt,
                used_reasoning,
                force_answer_input_tokens,
                trimmed_reasoning_tokens,
                was_truncated_to_fit,
            ) = build_gpt_oss_force_answer_from_continue_with_budget(
                tokenizer,
                continue_input,
                source_reasoning,
                max_input_tokens=max_force_answer_input_tokens,
            )
            payload = {"prompt": force_answer_prompt}
        else:
            (
                force_answer_prompt,
                used_reasoning,
                force_answer_input_tokens,
                trimmed_reasoning_tokens,
                was_truncated_to_fit,
            ) = build_force_answer_prompt_from_continue_with_budget(
                tokenizer,
                continue_input,
                source_reasoning,
                model_name=runtime["model_name"],
                max_input_tokens=max_force_answer_input_tokens,
            )
            payload = force_answer_prompt

        if (
            max_force_answer_input_tokens is not None
            and force_answer_input_tokens > max_force_answer_input_tokens
        ):
            skipped_force_answer_count += 1
            skipped_force_answer_due_to_context_count += 1
            continue

        if was_truncated_to_fit:
            truncation_count += 1
            total_trimmed_reasoning_tokens += max(trimmed_reasoning_tokens, 0)

        prompt_payloads.append(payload)
        prompt_meta.append(
            {
                "item": item,
                "id": puzzle_id,
                "step_idx": int(item.get("step_idx", 1)),
                "num_steps": int(
                    item.get(
                        "num_steps",
                        source_payload.get("num_progressive_steps", 1),
                    )
                ),
                "size": item.get("size"),
                "continue_input": continue_input,
                "continue_output": source_text,
                "source_reasoning": source_reasoning,
                "source_reasoning_tokens": count_tokens(tokenizer, source_reasoning),
                "original_partial_reasoning": item.get("original_partial_reasoning", "") or "",
                "original_partial_reasoning_tokens": item.get(
                    "original_partial_reasoning_tokens",
                    0,
                ),
                "source_sample_idx": item.get("sample_idx"),
                "used_reasoning": used_reasoning,
                "force_answer_input_tokens": force_answer_input_tokens,
                "trimmed_reasoning_tokens": trimmed_reasoning_tokens,
                "was_truncated_to_fit": was_truncated_to_fit,
            }
        )

    start_time = time.perf_counter()
    outputs = llm.generate(prompt_payloads, sampling_params) if prompt_payloads else []

    records: List[Dict[str, Any]] = []
    for output_object, meta in zip(outputs, prompt_meta):
        puzzle_id_int = int(meta["id"]) if str(meta["id"]).isdigit() else meta["id"]
        if puzzle_id_int not in private_solutions:
            raise KeyError(f"Missing private solution for puzzle id={meta['id']}")

        for sample_pos, sample_output in enumerate(output_object.outputs):
            if args.inherit_sample_idx_from_source:
                source_sample_idx = meta.get("source_sample_idx")
                if source_sample_idx is None:
                    raise ValueError(
                        "Source record is missing sample_idx while "
                        "--inherit-sample-idx-from-source is enabled."
                    )
                sample_idx = int(source_sample_idx)
            else:
                sample_idx = args.sample_idx_offset + sample_pos + 1
            if is_target_gpt_oss:
                raw_output = encoding.decode_utf8(sample_output.token_ids)
                final_text = raw_output
                prediction_table = extract_prediction_table(final_text)
                output_tokens = len(sample_output.token_ids)
                stored_model_output = (
                    GPT_OSS_ANALYSIS_MARKER + meta["used_reasoning"]
                    if meta["used_reasoning"]
                    else GPT_OSS_ANALYSIS_MARKER
                )
            else:
                raw_output = sample_output.text
                final_text = raw_output
                prediction_table = extract_prediction_table(raw_output)
                output_tokens = count_tokens(tokenizer, raw_output)
                stored_model_output = meta["used_reasoning"].strip()
                if stored_model_output:
                    stored_model_output += "\n</think>"
                else:
                    stored_model_output = "</think>"

            gold_solution = build_solution_table_from_solution(private_solutions[puzzle_id_int])
            score = score_prediction(gold_solution, prediction_table or {})

            records.append(
                {
                    "id": meta["id"],
                    "size": meta["size"],
                    "step_idx": meta["step_idx"],
                    "num_steps": meta["num_steps"],
                    "sample_idx": sample_idx,
                    "run_mode": RUN_MODE,
                    "model_input": meta["continue_input"],
                    "model_output": stored_model_output,
                    "final_output": final_text,
                    "continue_input": meta["continue_input"],
                    "continue_output": meta["continue_output"],
                    "continued_reasoning": meta["source_reasoning"],
                    "force_answer_input": output_object.prompt,
                    "force_answer_output": raw_output,
                    "source_reasoning": meta["source_reasoning"],
                    "source_reasoning_tokens": meta["source_reasoning_tokens"],
                    "original_partial_reasoning": meta["original_partial_reasoning"],
                    "original_partial_reasoning_tokens": meta[
                        "original_partial_reasoning_tokens"
                    ],
                    "used_reasoning": meta["used_reasoning"],
                    "used_reasoning_tokens": count_tokens(tokenizer, meta["used_reasoning"]),
                    "pred_solution": prediction_table,
                    "gold_solution": gold_solution,
                    "parse_failed": prediction_table is None,
                    "correct_cells": score["correct_cells"],
                    "total_cells": score["total_cells"],
                    "solved": score["solved"],
                    "input_tokens": meta["force_answer_input_tokens"],
                    "output_tokens": output_tokens,
                    "force_answer_input_tokens": meta["force_answer_input_tokens"],
                    "trimmed_reasoning_tokens": meta["trimmed_reasoning_tokens"],
                    "was_truncated_to_fit": meta["was_truncated_to_fit"],
                    "force_answer_was_skipped": False,
                    "force_answer_skip_reason": None,
                }
            )

    elapsed_seconds = time.perf_counter() - start_time
    seen_num_steps = max((int(each.get("num_steps", 1)) for each in records), default=1)
    receiver_force_full_path = (
        args.receiver_force_full_results_path
        or infer_receiver_force_from_full_path(args.source_results_path)
    )
    if not Path(receiver_force_full_path).is_file():
        raise FileNotFoundError(
            "Missing receiver self force-from-full results file for step0 merge: "
            f"{receiver_force_full_path}"
        )
    continue_puzzle_ids = {str(each["id"]) for each in records}
    sample_indices = sorted(
        {
            int(each["sample_idx"])
            for each in records
            if each.get("sample_idx") is not None
        }
    ) or [args.sample_idx_offset + 1]
    step0_records, force_full_total = load_step0_records_from_force_full(
        receiver_force_full_path,
        continue_puzzle_ids=continue_puzzle_ids,
        num_steps=seen_num_steps,
        sample_indices=sample_indices,
    )
    records = step0_records + records
    progressive_summary = summarize_progressive_records(records, seen_num_steps)

    default_output_path, default_summary_output_path = build_default_output_paths(
        args.source_results_path
    )
    output_path = args.output_path or default_output_path
    summary_output_path = args.summary_output_path or default_summary_output_path
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_output_path).parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "model_name": runtime["model_name"],
        "dataset_name": DEFAULT_DATASET_NAME,
        "dataset_config": DEFAULT_DATASET_CONFIG,
        "private_split": args.private_split,
        "private_dataset_path": (
            str(Path(args.private_dataset_path).expanduser().resolve())
            if args.private_dataset_path
            else None
        ),
        "run_mode": RUN_MODE,
        "decode_mode": args.decode_mode,
        "reasoning_effort": args.reasoning_effort if is_target_gpt_oss else None,
        "sampling_params": sampling_kwargs,
        "force_answer_sampling_params": sampling_kwargs,
        "num_samples": args.num_samples,
        "sample_idx_offset": args.sample_idx_offset,
        "inherit_sample_idx_from_source": args.inherit_sample_idx_from_source,
        "force_answer_max_tokens": args.force_answer_max_tokens,
        "source_results_path": str(Path(args.source_results_path).resolve()),
        "source_field": args.source_field,
        "source_format": source_format,
        "source_model_label": args.source_model_label,
        "receiver_force_full_results_path": str(Path(receiver_force_full_path).resolve()),
        "num_step0_records": len(step0_records),
        "num_force_full_records": force_full_total,
        "num_source_records": len(source_records),
        "num_attempted_force_answer_prompts": len(source_records),
        "num_skipped_force_answer_prompts": skipped_force_answer_count,
        "num_skipped_force_answer_due_to_context": skipped_force_answer_due_to_context_count,
        "num_truncated_force_answer_prompts": truncation_count,
        "trimmed_reasoning_tokens": total_trimmed_reasoning_tokens,
        "progressive": progressive_summary,
        "timing": build_timing_metadata(start_time, start_time + elapsed_seconds),
    }

    save_res(records, output_path, metadata=metadata)

    if skipped_force_answer_count:
        print(
            "Force-answer skipped due to context overflow: "
            f"{skipped_force_answer_count}/{len(source_records)}"
        )
    if truncation_count:
        print(
            f"Force-answer reasoning truncated: {truncation_count}/{len(records)} "
            f"(trimmed_reasoning_tokens={total_trimmed_reasoning_tokens})"
        )

    size_metrics, overall_metrics = aggregate_metrics(records, elapsed_seconds)
    for size in sorted({str(each.get("size")) for each in records if each.get("size") is not None}):
        print(format_size_summary(size, size_metrics.get(size, build_empty_size_metrics())))

    header_lines = [
        f"run_mode={RUN_MODE}",
        f"source_results_path={metadata['source_results_path']}",
        f"source_model_label={args.source_model_label}",
        f"source_format={source_format}",
        f"source_field={args.source_field}",
        f"reasoning_effort={args.reasoning_effort if is_target_gpt_oss else 'n/a'}",
        f"temperature={runtime['sampling_kwargs'].get('temperature', args.temperature)}",
        f"top_p={runtime['sampling_kwargs'].get('top_p', args.top_p)}",
        f"force_answer_max_tokens={args.force_answer_max_tokens}",
    ]

    if progressive_summary is not None:
        header_lines.append("")
        header_lines.append("------progressive step summary------")
        for step_name, puzzle_acc in progressive_summary["puzzle_acc_by_step"].items():
            solved = progressive_summary["num_solved_by_step"][step_name]
            parse_failed = progressive_summary["parse_failed_by_step"][step_name]
            cell_acc = progressive_summary["cell_acc_by_step"][step_name]
            header_lines.append(
                f"{step_name}: solved={solved}/{progressive_summary['num_total_per_step']}, "
                f"puzzle_acc={puzzle_acc:.4f}, cell_acc={cell_acc:.4f}, "
                f"parse_failed={parse_failed}"
            )

    save_run_summary(
        size_metrics,
        overall_metrics,
        summary_output_path,
        header_lines=header_lines,
    )

    if progressive_summary is not None:
        print("progressive puzzle_acc by step:")
        for step_name, puzzle_acc in progressive_summary["puzzle_acc_by_step"].items():
            print(f"  {step_name}: {puzzle_acc:.4f}")

    print(
        f"overall: puzzles={overall_metrics['total_puzzles']}, "
        f"puzzle_acc={overall_metrics['puzzle_acc']:.4f}, "
        f"cell_acc={overall_metrics['cell_acc']:.4f}"
    )
    print(f"results saved to {output_path}")
    print(f"summary saved to {summary_output_path}")


if __name__ == "__main__":
    with torch.no_grad():
        main()
