import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, TextIO, Tuple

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
    get_default_config_path,
    resolve_sampling_settings,
    split_text_into_sentences,
    validate_thinking_prefill_input,
)
from software.core.aime_vllm_gpt_oss_common import (
    GPT_OSS_ANALYSIS_MARKER,
    validate_gpt_oss_reasoning_input,
)
from software.core.zebralogic_common import (
    DEFAULT_DATASET_CONFIG,
    DEFAULT_DATASET_NAME,
    aggregate_metrics,
    build_empty_size_metrics,
    build_solution_table_from_solution,
    extract_prediction_table,
    extract_text_after_final_channel,
    format_size_summary,
    generate_prompt,
    get_default_prompt_path,
    load_private_solutions,
    load_zebra_logic,
    maybe_apply_thinking_chat_template,
    resolve_selected_sizes,
    save_res,
    save_run_summary,
    score_prediction,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Zebralogic progressive prefill true continuation using prepared reasoning prefixes."
        )
    )
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--config", type=str, default=get_default_config_path())
    parser.add_argument(
        "--decode-mode",
        type=str,
        choices=["config", "greedy"],
        default="config",
    )
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--private_split", type=str, default="test")
    parser.add_argument("--dataset-path", type=str, default=None)
    parser.add_argument("--private-dataset-path", type=str, default=None)
    parser.add_argument("--selected_sizes", type=str, default="medium,large")
    parser.add_argument("--prompt-path", type=str, default=get_default_prompt_path())
    parser.add_argument("--output-path", type=str, default=None)
    parser.add_argument("--summary-output-path", type=str, default=None)
    parser.add_argument("--gpu_util", "-gu", type=str, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--min_p", type=float, default=None)
    parser.add_argument(
        "--continue-max-tokens",
        type=int,
        default=32768,
        help="Stage-1 continue generation max tokens.",
    )
    parser.add_argument("--prepared-prefixes-path", type=str, required=True)
    parser.add_argument("--source-model-label", type=str, default=None)
    parser.add_argument("--num-progressive-steps", type=int, default=10)
    parser.add_argument("--reasoning_effort", type=str, default="medium")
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
        help="Added to each emitted sample_idx for chunked sampling runs.",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Split the selected puzzles into this many shards.",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="0-based shard index to run when --num-shards > 1.",
    )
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
        # Some tokenizers collapse a single-item batch into one flat list.
        if input_ids and isinstance(input_ids[0], int):
            input_ids = [input_ids]
        batch_counts = [len(ids) for ids in input_ids]
    except Exception:
        batch_counts = [count_tokens(tokenizer, text) for text in non_empty_texts]

    for idx, token_count in zip(non_empty_indices, batch_counts):
        counts[idx] = token_count
    return counts


def build_continue_prompt_with_budget(
    tokenizer: object,
    base_prompt: str,
    reasoning: str,
    *,
    model_name: str,
    max_input_tokens: int | None,
) -> tuple[str, str, int, int, bool]:
    if max_input_tokens is None:
        model_input = base_prompt + build_model_thinking_prefill(
            model_name=model_name,
            partial_reasoning=reasoning,
            close_thinking=False,
            force_answer=False,
        )
        validate_thinking_prefill_input(model_input, "continue")
        return model_input, reasoning, count_tokens(tokenizer, model_input), 0, False

    fixed_prompt = base_prompt + build_model_thinking_prefill(
        model_name=model_name,
        partial_reasoning="",
        close_thinking=False,
        force_answer=False,
    )
    validate_thinking_prefill_input(fixed_prompt, "continue")
    fixed_tokens = count_tokens(tokenizer, fixed_prompt)
    if fixed_tokens > max_input_tokens:
        raise ValueError(
            "Prompt scaffold already exceeds the input token budget: "
            f"fixed_tokens={fixed_tokens}, max_input_tokens={max_input_tokens}."
        )

    model_input = base_prompt + build_model_thinking_prefill(
        model_name=model_name,
        partial_reasoning=reasoning,
        close_thinking=False,
        force_answer=False,
    )
    validate_thinking_prefill_input(model_input, "continue")
    input_tokens = count_tokens(tokenizer, model_input)
    if input_tokens <= max_input_tokens:
        return model_input, reasoning, input_tokens, 0, False

    sentences = split_text_into_sentences(tokenizer, reasoning)
    if not sentences:
        return fixed_prompt, "", fixed_tokens, 0, True

    original_reasoning_tokens = count_tokens(tokenizer, reasoning)
    candidate_reasonings: List[str] = []
    candidate_prompts: List[str] = []
    for keep_count in range(len(sentences) - 1, -1, -1):
        candidate_reasoning = " ".join(sentences[:keep_count]).strip()
        model_input = base_prompt + build_model_thinking_prefill(
            model_name=model_name,
            partial_reasoning=candidate_reasoning,
            close_thinking=False,
            force_answer=False,
        )
        validate_thinking_prefill_input(model_input, "continue")
        candidate_reasonings.append(candidate_reasoning)
        candidate_prompts.append(model_input)

    prompt_token_counts = count_tokens_batch(tokenizer, candidate_prompts)
    reasoning_token_counts = count_tokens_batch(tokenizer, candidate_reasonings)
    for candidate_reasoning, model_input, input_tokens, candidate_reasoning_tokens in zip(
        candidate_reasonings,
        candidate_prompts,
        prompt_token_counts,
        reasoning_token_counts,
    ):
        if input_tokens <= max_input_tokens:
            trimmed_reasoning_tokens = (
                original_reasoning_tokens - candidate_reasoning_tokens
            )
            return (
                model_input,
                candidate_reasoning,
                input_tokens,
                trimmed_reasoning_tokens,
                True,
            )

    return fixed_prompt, "", fixed_tokens, original_reasoning_tokens, True


def build_gpt_oss_base_prompt_text(prompt: str, encoding, system_message) -> str:
    from openai_harmony import Conversation, Message, Role

    conversation = Conversation.from_messages(
        [
            Message.from_role_and_content(Role.SYSTEM, system_message),
            Message.from_role_and_content(Role.USER, prompt),
        ]
    )
    return encoding.decode_utf8(
        encoding.render_conversation_for_completion(conversation, Role.ASSISTANT)
    )


def build_gpt_oss_continue_prompt(
    base_prompt_text: str,
    partial_analysis: str,
) -> str:
    normalized_analysis = (partial_analysis or "").strip()
    suffix = GPT_OSS_ANALYSIS_MARKER
    if normalized_analysis:
        suffix += normalized_analysis
    prompt_text = base_prompt_text + suffix
    validate_gpt_oss_reasoning_input(prompt_text, "continue")
    return prompt_text


def build_gpt_oss_continue_prompt_with_budget(
    tokenizer: object,
    base_prompt_text: str,
    partial_analysis: str,
    *,
    max_input_tokens: int | None,
) -> tuple[str, str, int, int, bool]:
    fixed_prompt = build_gpt_oss_continue_prompt(base_prompt_text, "")
    fixed_tokens = count_tokens(tokenizer, fixed_prompt)
    if max_input_tokens is not None and fixed_tokens > max_input_tokens:
        raise ValueError(
            "Prompt scaffold already exceeds the input token budget: "
            f"fixed_tokens={fixed_tokens}, max_input_tokens={max_input_tokens}."
        )

    prompt_text = build_gpt_oss_continue_prompt(base_prompt_text, partial_analysis)
    prompt_tokens = count_tokens(tokenizer, prompt_text)
    if max_input_tokens is None or prompt_tokens <= max_input_tokens:
        return prompt_text, partial_analysis, prompt_tokens, 0, False

    sentences = split_text_into_sentences(tokenizer, partial_analysis)
    if not sentences:
        return fixed_prompt, "", fixed_tokens, 0, True

    original_reasoning_tokens = count_tokens(tokenizer, partial_analysis)
    candidate_analyses: List[str] = []
    candidate_prompts: List[str] = []
    for keep_count in range(len(sentences) - 1, -1, -1):
        candidate_analysis = " ".join(sentences[:keep_count]).strip()
        prompt_text = build_gpt_oss_continue_prompt(base_prompt_text, candidate_analysis)
        candidate_analyses.append(candidate_analysis)
        candidate_prompts.append(prompt_text)

    prompt_token_counts = count_tokens_batch(tokenizer, candidate_prompts)
    analysis_token_counts = count_tokens_batch(tokenizer, candidate_analyses)
    for candidate_analysis, prompt_text, prompt_tokens, candidate_analysis_tokens in zip(
        candidate_analyses,
        candidate_prompts,
        prompt_token_counts,
        analysis_token_counts,
    ):
        if prompt_tokens <= max_input_tokens:
            trimmed_reasoning_tokens = (
                original_reasoning_tokens - candidate_analysis_tokens
            )
            return (
                prompt_text,
                candidate_analysis,
                prompt_tokens,
                trimmed_reasoning_tokens,
                True,
            )

    return fixed_prompt, "", fixed_tokens, original_reasoning_tokens, True


def load_prepared_prefix_map(path: str) -> Tuple[dict, Dict[str, Dict[str, Any]]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    prepared_map: Dict[str, Dict[str, Any]] = {}
    for item in payload.get("prepared_prefixes", []):
        puzzle_id = item.get("puzzle_id")
        if puzzle_id is None:
            continue
        prepared_map[str(puzzle_id)] = item

    return payload, prepared_map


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

    return {
        "num_steps": num_steps,
        "num_total_per_step": len({str(each["id"]) for each in records}),
        "puzzle_acc_by_step": puzzle_acc_by_step,
        "cell_acc_by_step": cell_acc_by_step,
        "num_solved_by_step": num_solved_by_step,
        "parse_failed_by_step": parse_failed_by_step,
    }


def add_sample_suffix(path: str, *, num_samples: int, sample_idx_offset: int) -> str:
    if num_samples == 1 and sample_idx_offset == 0:
        return path
    start_idx = sample_idx_offset + 1
    end_idx = sample_idx_offset + num_samples
    suffix = f"sample{start_idx}" if start_idx == end_idx else f"sample{start_idx}to{end_idx}"
    source_path = Path(path)
    return str(source_path.with_name(f"{source_path.stem}_{suffix}{source_path.suffix}"))


def add_shard_suffix(path: str, *, num_shards: int, shard_index: int) -> str:
    if num_shards == 1:
        return path
    source_path = Path(path)
    shard_suffix = f"shard{shard_index + 1}of{num_shards}"
    return str(source_path.with_name(f"{source_path.stem}_{shard_suffix}{source_path.suffix}"))


def select_records_for_shard(
    records: List[Dict[str, Any]],
    *,
    num_shards: int,
    shard_index: int,
) -> List[Dict[str, Any]]:
    if num_shards == 1:
        return records
    return [record for idx, record in enumerate(records) if idx % num_shards == shard_index]


def resolve_output_paths(args: argparse.Namespace, runtime_model_name: str) -> Tuple[str, str]:
    model_label = runtime_model_name.split("/")[-1]
    source_label = args.source_model_label or Path(args.prepared_prefixes_path).stem
    run_dir = Path("runs") / "zebralogic" / model_label
    run_dir.mkdir(parents=True, exist_ok=True)

    output_path = args.output_path or str(
        run_dir
        / (
            f"{model_label}_vllm_zebralogic_progressive_prefill_continue_"
            f"from_{source_label}.json"
        )
    )
    summary_output_path = args.summary_output_path or str(
        run_dir
        / (
            f"{model_label}_vllm_zebralogic_progressive_prefill_continue_"
            f"from_{source_label}_summary.txt"
        )
    )
    output_path = add_sample_suffix(
        output_path,
        num_samples=args.num_samples,
        sample_idx_offset=args.sample_idx_offset,
    )
    output_path = add_shard_suffix(
        output_path,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )
    summary_path_obj = Path(summary_output_path)
    summary_stem = summary_path_obj.stem
    if summary_stem.endswith("_summary"):
        summary_base = summary_path_obj.with_name(
            f"{summary_stem[:-len('_summary')]}{summary_path_obj.suffix}"
        )
        summary_output_path = add_sample_suffix(
            str(summary_base),
            num_samples=args.num_samples,
            sample_idx_offset=args.sample_idx_offset,
        )
        summary_output_path = str(
            Path(summary_output_path).with_name(
                f"{Path(summary_output_path).stem}_summary{Path(summary_output_path).suffix}"
            )
        )
    else:
        summary_output_path = add_sample_suffix(
            str(summary_path_obj),
            num_samples=args.num_samples,
            sample_idx_offset=args.sample_idx_offset,
        )
    summary_output_path = add_shard_suffix(
        summary_output_path,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_output_path).parent.mkdir(parents=True, exist_ok=True)
    return output_path, summary_output_path


def build_stream_output_path(output_path: str) -> str:
    path_obj = Path(output_path)
    return str(path_obj.with_name(f"{path_obj.stem}.jsonl"))


def write_stream_metadata(stream_handle: TextIO, metadata: Dict[str, Any]) -> None:
    stream_handle.write(
        json.dumps({"_type": "metadata", "payload": metadata}, ensure_ascii=False) + "\n"
    )
    stream_handle.flush()


def append_stream_record(stream_handle: TextIO, record: Dict[str, Any]) -> None:
    stream_handle.write(
        json.dumps({"_type": "record", "payload": record}, ensure_ascii=False) + "\n"
    )
    stream_handle.flush()


def main() -> None:
    args = parse_args()
    if args.continue_max_tokens <= 0:
        raise ValueError("--continue-max-tokens must be a positive integer.")
    if args.num_progressive_steps <= 0:
        raise ValueError("--num-progressive-steps must be a positive integer.")
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be a positive integer.")
    if args.sample_idx_offset < 0:
        raise ValueError("--sample-idx-offset must be >= 0.")
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be a positive integer.")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(
            f"--shard-index must be in [0, {args.num_shards - 1}] when --num-shards={args.num_shards}."
        )
    if args.gpu_memory_utilization is None and args.gpu_util is not None:
        args.gpu_memory_utilization = float(args.gpu_util)

    prepared_payload, prepared_prefix_map = load_prepared_prefix_map(args.prepared_prefixes_path)
    prepared_num_steps = prepared_payload.get("num_progressive_steps")
    if prepared_num_steps != args.num_progressive_steps:
        raise ValueError(
            f"Prepared prefixes were built with num_progressive_steps={prepared_num_steps}, "
            f"but --num-progressive-steps={args.num_progressive_steps}."
        )

    if not args.source_model_label:
        args.source_model_label = prepared_payload.get("source_model_label")

    runtime = resolve_sampling_settings(
        config_path=args.config,
        model_name=args.model,
        decode_mode=args.decode_mode,
        max_tokens=args.continue_max_tokens,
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

    continue_sampling_kwargs = dict(runtime["sampling_kwargs"])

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
        system_message = SystemContent.new().with_reasoning_effort(effort_map[effort_key])
        sampling_params = SamplingParams(
            n=args.num_samples,
            stop_token_ids=stop_token_ids,
            **continue_sampling_kwargs,
        )
    else:
        encoding = None
        system_message = None
        sampling_params = SamplingParams(
            n=args.num_samples,
            **continue_sampling_kwargs,
        )

    output_path, summary_output_path = resolve_output_paths(args, runtime["model_name"])
    stream_output_path = build_stream_output_path(output_path)
    full_test_df = load_zebra_logic(args.split, dataset_path=args.dataset_path)
    selected_sizes, selected_test_df = resolve_selected_sizes(
        full_test_df,
        args.selected_sizes,
    )
    selected_test_df = select_records_for_shard(
        selected_test_df,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )
    print("selected sizes:\n" + "\n".join(selected_sizes))
    print(
        f"running shard {args.shard_index + 1}/{args.num_shards}: "
        f"puzzles={len(selected_test_df)}"
    )

    private_solutions = load_private_solutions(args.private_split, dataset_path=args.private_dataset_path)

    max_model_len = infer_max_model_len(llm, tokenizer)
    max_continue_input_tokens = None
    if max_model_len is not None:
        max_continue_input_tokens = max(max_model_len - sampling_params.max_tokens, 0)
        if max_continue_input_tokens <= 0:
            raise ValueError(
                "Invalid token budget for continue prompts: "
                f"max_model_len={max_model_len}, "
                f"generation_max_tokens={sampling_params.max_tokens}."
            )

    prompt_payloads: List[Any] = []
    prompt_meta: List[Dict[str, Any]] = []
    skipped_continue_count = 0
    skipped_continue_due_to_context_count = 0
    total_trimmed_reasoning_tokens = 0
    truncation_count = 0

    for curr in selected_test_df:
        puzzle_id = str(curr["id"])
        prepared_item = prepared_prefix_map.get(puzzle_id)
        if prepared_item is None:
            raise KeyError(
                f"Missing prepared prefixes for puzzle id={puzzle_id} in "
                f"{args.prepared_prefixes_path}."
            )

        progressive_solutions = prepared_item.get("progressive_solutions", [])
        progressive_solution_tokens = prepared_item.get("progressive_solution_tokens", [])
        if len(progressive_solutions) != args.num_progressive_steps:
            raise ValueError(
                f"puzzle id={puzzle_id} has {len(progressive_solutions)} prepared steps, "
                f"expected {args.num_progressive_steps}."
            )

        prompt = generate_prompt(curr, args.prompt_path)
        if is_target_gpt_oss:
            base_prompt = build_gpt_oss_base_prompt_text(prompt, encoding, system_message)
        else:
            base_prompt = maybe_apply_thinking_chat_template(tokenizer, prompt)

        for step_idx, partial_reasoning in enumerate(progressive_solutions, start=1):
            original_partial_tokens = (
                progressive_solution_tokens[step_idx - 1]
                if step_idx - 1 < len(progressive_solution_tokens)
                else None
            )

            if is_target_gpt_oss:
                (
                    continue_prompt,
                    used_reasoning,
                    continue_input_tokens,
                    trimmed_reasoning_tokens,
                    was_truncated_to_fit,
                ) = build_gpt_oss_continue_prompt_with_budget(
                    tokenizer,
                    base_prompt,
                    partial_reasoning,
                    max_input_tokens=max_continue_input_tokens,
                )
                payload = {"prompt": continue_prompt}
            else:
                (
                    continue_prompt,
                    used_reasoning,
                    continue_input_tokens,
                    trimmed_reasoning_tokens,
                    was_truncated_to_fit,
                ) = build_continue_prompt_with_budget(
                    tokenizer,
                    base_prompt,
                    partial_reasoning,
                    model_name=runtime["model_name"],
                    max_input_tokens=max_continue_input_tokens,
                )
                payload = continue_prompt

            if (
                max_continue_input_tokens is not None
                and continue_input_tokens > max_continue_input_tokens
            ):
                skipped_continue_count += 1
                skipped_continue_due_to_context_count += 1
                continue

            if was_truncated_to_fit:
                truncation_count += 1
                if original_partial_tokens is not None:
                    total_trimmed_reasoning_tokens += max(
                        original_partial_tokens - count_tokens(tokenizer, used_reasoning),
                        0,
                    )

            prompt_payloads.append(payload)
            prompt_meta.append(
                {
                    "curr": curr,
                    "step_idx": step_idx,
                    "num_steps": args.num_progressive_steps,
                    "base_prompt": base_prompt,
                    "continue_prompt": continue_prompt,
                    "source_reasoning": prepared_item.get("full_solution", "") or "",
                    "source_reasoning_tokens": prepared_item.get("full_solution_tokens", 0),
                    "original_partial_reasoning": partial_reasoning,
                    "original_partial_reasoning_tokens": original_partial_tokens,
                    "used_reasoning": used_reasoning,
                    "continue_input_tokens": continue_input_tokens,
                    "trimmed_reasoning_tokens": trimmed_reasoning_tokens,
                    "was_truncated_to_fit": was_truncated_to_fit,
                }
            )

    start_time = time.perf_counter()
    outputs = llm.generate(prompt_payloads, sampling_params) if prompt_payloads else []

    records = []

    metadata = {
        "model_name": runtime["model_name"],
        "dataset_name": DEFAULT_DATASET_NAME,
        "dataset_config": DEFAULT_DATASET_CONFIG,
        "dataset_split": args.split,
        "dataset_path": (
            str(Path(args.dataset_path).expanduser().resolve())
            if args.dataset_path
            else None
        ),
        "private_split": args.private_split,
        "private_dataset_path": (
            str(Path(args.private_dataset_path).expanduser().resolve())
            if args.private_dataset_path
            else None
        ),
        "selected_sizes": selected_sizes,
        "prompt_name": Path(args.prompt_path).stem,
        "prompt_path": str(Path(args.prompt_path).resolve()),
        "run_mode": "progressive_prefill_continue",
        "decode_mode": args.decode_mode,
        "reasoning_effort": args.reasoning_effort if is_target_gpt_oss else None,
        "sampling_params": runtime["sampling_kwargs"],
        "continue_sampling_params": continue_sampling_kwargs,
        "continue_max_tokens": args.continue_max_tokens,
        "prepared_prefixes_path": str(Path(args.prepared_prefixes_path).resolve()),
        "source_model_label": args.source_model_label,
        "num_progressive_steps": args.num_progressive_steps,
        "num_samples": args.num_samples,
        "sample_idx_offset": args.sample_idx_offset,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "num_attempted_continue_prompts": len(selected_test_df) * args.num_progressive_steps,
        "num_skipped_continue_prompts": skipped_continue_count,
        "num_skipped_continue_due_to_context": skipped_continue_due_to_context_count,
        "num_truncated_prefills": truncation_count,
        "trimmed_reasoning_tokens": total_trimmed_reasoning_tokens,
        "stream_output_path": str(Path(stream_output_path).resolve()),
    }

    with open(stream_output_path, "w", encoding="utf-8") as stream_handle:
        write_stream_metadata(stream_handle, metadata)

        for output_object, meta in zip(outputs, prompt_meta):
            curr = meta["curr"]
            if curr["id"] not in private_solutions:
                raise KeyError(f"Missing private solution for puzzle id={curr['id']}")
            gold_solution = build_solution_table_from_solution(private_solutions[curr["id"]])

            for sample_pos, generated in enumerate(output_object.outputs, start=1):
                if is_target_gpt_oss:
                    continue_output = encoding.decode_utf8(generated.token_ids)
                    final_text = extract_text_after_final_channel(continue_output) or ""
                    prediction_table = extract_prediction_table(final_text)
                    output_tokens = len(generated.token_ids)
                    model_output = (
                        GPT_OSS_ANALYSIS_MARKER + meta["used_reasoning"]
                        if meta["used_reasoning"]
                        else GPT_OSS_ANALYSIS_MARKER
                    )
                else:
                    continue_output = generated.text
                    final_text = continue_output
                    prediction_table = extract_prediction_table(continue_output, strip_thinking=True)
                    output_tokens = count_tokens(tokenizer, continue_output)
                    model_output = meta["used_reasoning"].strip()

                score = score_prediction(gold_solution, prediction_table or {})

                record = {
                    "id": curr["id"],
                    "size": curr["size"],
                    "step_idx": meta["step_idx"],
                    "sample_idx": args.sample_idx_offset + sample_pos,
                    "num_steps": meta["num_steps"],
                    "run_mode": "progressive_prefill_continue",
                    "model_input": meta["base_prompt"],
                    "model_output": model_output,
                    "final_output": final_text,
                    "continue_input": output_object.prompt,
                    "continue_output": continue_output,
                    "continued_reasoning": continue_output,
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
                    "input_tokens": meta["continue_input_tokens"],
                    "output_tokens": output_tokens,
                    "continue_input_tokens": meta["continue_input_tokens"],
                    "continue_output_tokens": output_tokens,
                    "trimmed_reasoning_tokens": meta["trimmed_reasoning_tokens"],
                    "was_truncated_to_fit": meta["was_truncated_to_fit"],
                    "continue_was_skipped": False,
                    "continue_skip_reason": None,
                }
                records.append(record)
                append_stream_record(stream_handle, record)

    elapsed_seconds = time.perf_counter() - start_time
    progressive_summary = summarize_progressive_records(records, args.num_progressive_steps)
    metadata["progressive"] = progressive_summary
    metadata["timing"] = build_timing_metadata(start_time, start_time + elapsed_seconds)

    save_res(records, output_path, metadata=metadata)

    if skipped_continue_count:
        print(
            "Continue skipped due to context overflow: "
            f"{skipped_continue_count}/{len(selected_test_df) * args.num_progressive_steps}"
        )
    if truncation_count:
        print(
            f"Prefill truncated to fit context: {truncation_count}/{len(records)} "
            f"(trimmed_reasoning_tokens={total_trimmed_reasoning_tokens})"
        )

    size_metrics, overall_metrics = aggregate_metrics(records, elapsed_seconds)
    for size in selected_sizes:
        print(format_size_summary(size, size_metrics.get(size, build_empty_size_metrics())))

    header_lines = [
        "run_mode=progressive_prefill_continue",
        f"prepared_prefixes_path={metadata['prepared_prefixes_path']}",
        f"source_model_label={args.source_model_label}",
        f"num_progressive_steps={args.num_progressive_steps}",
        f"reasoning_effort={args.reasoning_effort if is_target_gpt_oss else 'n/a'}",
        f"temperature={runtime['sampling_kwargs'].get('temperature', args.temperature)}",
        f"top_p={runtime['sampling_kwargs'].get('top_p', args.top_p)}",
        f"continue_max_tokens={args.continue_max_tokens}",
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
    print(f"streaming records saved to {stream_output_path}")


if __name__ == "__main__":
    with torch.no_grad():
        main()
