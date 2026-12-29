import argparse
import json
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
    get_default_config_path,
    resolve_sampling_settings,
    split_text_into_sentences,
    validate_thinking_prefill_input,
)
from software.core.aime_vllm_gpt_oss_common import (
    GPT_OSS_ANALYSIS_MARKER,
    GPT_OSS_FINAL_BRIDGE_MARKER,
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

FORCED_ANSWER_PREFIX = (
    "Based on the reasoning so far, the final answer is"
)


def safe_decode_utf8_token_ids(encoding: object, token_ids: List[int]) -> tuple[str, int]:
    """Decode GPT-OSS token ids, trimming a truncated UTF-8 tail if needed."""
    try:
        return encoding.decode_utf8(token_ids), 0
    except Exception:
        pass

    for dropped in range(1, min(len(token_ids), 8) + 1):
        try:
            return encoding.decode_utf8(token_ids[:-dropped]), dropped
        except Exception:
            continue
    raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Zebralogic progressive prefill force-answer using prepared reasoning prefixes."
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
    parser.add_argument("--selected_sizes", type=str, default="all")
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
    parser.add_argument("--force-answer-max-tokens", type=int, default=256)
    parser.add_argument("--prepared-prefixes-path", type=str, required=True)
    parser.add_argument("--source-model-label", type=str, default=None)
    parser.add_argument("--num-progressive-steps", type=int, default=10)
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
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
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


def build_force_answer_prompt_with_budget(
    tokenizer: object,
    base_prompt: str,
    reasoning: str,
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
    fixed_prompt = base_prompt + forced_suffix
    fixed_tokens = count_tokens(tokenizer, fixed_prompt)

    if max_input_tokens is not None and fixed_tokens > max_input_tokens:
        raise ValueError(
            "Prompt scaffold already exceeds the input token budget: "
            f"fixed_tokens={fixed_tokens}, max_input_tokens={max_input_tokens}."
        )

    model_input = (
        base_prompt
        + build_model_thinking_prefill(
            model_name=model_name,
            partial_reasoning=reasoning,
            close_thinking=True,
            force_answer=False,
        )
        + FORCED_ANSWER_PREFIX
    )
    validate_thinking_prefill_input(
        model_input,
        "force_answer",
        forced_answer_prefix=FORCED_ANSWER_PREFIX,
    )
    input_tokens = count_tokens(tokenizer, model_input)
    if max_input_tokens is None or input_tokens <= max_input_tokens:
        return model_input, reasoning, input_tokens, 0, False

    sentences = split_text_into_sentences(tokenizer, reasoning)
    if not sentences:
        validate_thinking_prefill_input(
            fixed_prompt,
            "force_answer",
            forced_answer_prefix=FORCED_ANSWER_PREFIX,
        )
        return fixed_prompt, "", fixed_tokens, 0, True

    candidate_sentences = list(sentences)
    original_reasoning_tokens = count_tokens(tokenizer, reasoning)
    while candidate_sentences:
        candidate_sentences.pop()
        candidate_reasoning = " ".join(candidate_sentences).strip()
        model_input = (
            base_prompt
            + build_model_thinking_prefill(
                model_name=model_name,
                partial_reasoning=candidate_reasoning,
                close_thinking=True,
                force_answer=False,
            )
            + FORCED_ANSWER_PREFIX
        )
        validate_thinking_prefill_input(
            model_input,
            "force_answer",
            forced_answer_prefix=FORCED_ANSWER_PREFIX,
        )
        input_tokens = count_tokens(tokenizer, model_input)
        if input_tokens <= max_input_tokens:
            trimmed_reasoning_tokens = (
                original_reasoning_tokens - count_tokens(tokenizer, candidate_reasoning)
            )
            return (
                model_input,
                candidate_reasoning,
                input_tokens,
                trimmed_reasoning_tokens,
                True,
            )

    validate_thinking_prefill_input(
        fixed_prompt,
        "force_answer",
        forced_answer_prefix=FORCED_ANSWER_PREFIX,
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


def build_gpt_oss_force_answer_prompt(base_prompt_text: str, partial_analysis: str) -> str:
    normalized_analysis = (partial_analysis or "").strip()
    suffix = GPT_OSS_ANALYSIS_MARKER
    if normalized_analysis:
        suffix += normalized_analysis
    suffix += GPT_OSS_FINAL_BRIDGE_MARKER + FORCED_ANSWER_PREFIX
    prompt_text = base_prompt_text + suffix
    validate_gpt_oss_reasoning_input(
        prompt_text,
        "force_answer",
        require_forced_answer_prefix=FORCED_ANSWER_PREFIX,
    )
    return prompt_text


def build_gpt_oss_force_answer_prompt_with_budget(
    tokenizer: object,
    base_prompt_text: str,
    partial_analysis: str,
    *,
    max_input_tokens: int | None,
) -> tuple[str, str, int, int, bool]:
    fixed_prompt = build_gpt_oss_force_answer_prompt(base_prompt_text, "")
    fixed_tokens = count_tokens(tokenizer, fixed_prompt)
    if max_input_tokens is not None and fixed_tokens > max_input_tokens:
        raise ValueError(
            "Prompt scaffold already exceeds the input token budget: "
            f"fixed_tokens={fixed_tokens}, max_input_tokens={max_input_tokens}."
        )

    prompt_text = build_gpt_oss_force_answer_prompt(base_prompt_text, partial_analysis)
    prompt_tokens = count_tokens(tokenizer, prompt_text)
    if max_input_tokens is None or prompt_tokens <= max_input_tokens:
        return prompt_text, partial_analysis, prompt_tokens, 0, False

    sentences = split_text_into_sentences(tokenizer, partial_analysis)
    if not sentences:
        return fixed_prompt, "", fixed_tokens, 0, True

    candidate_sentences = list(sentences)
    original_reasoning_tokens = count_tokens(tokenizer, partial_analysis)
    while candidate_sentences:
        candidate_sentences.pop()
        candidate_analysis = " ".join(candidate_sentences).strip()
        prompt_text = build_gpt_oss_force_answer_prompt(base_prompt_text, candidate_analysis)
        prompt_tokens = count_tokens(tokenizer, prompt_text)
        if prompt_tokens <= max_input_tokens:
            trimmed_reasoning_tokens = (
                original_reasoning_tokens - count_tokens(tokenizer, candidate_analysis)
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

    has_zero_step = 0 in grouped
    step_start = 0 if has_zero_step else 1

    puzzle_acc_by_step: Dict[str, float] = {}
    cell_acc_by_step: Dict[str, float] = {}
    num_solved_by_step: Dict[str, int] = {}
    parse_failed_by_step: Dict[str, int] = {}

    num_total_by_step: Dict[str, int] = {}
    for step_idx in range(step_start, num_steps + 1):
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
        num_total_by_step[step_key] = total

    return {
        "num_steps": num_steps,
        "num_total_per_step": max(num_total_by_step.values(), default=0),
        "num_total_by_step": num_total_by_step,
        "puzzle_acc_by_step": puzzle_acc_by_step,
        "cell_acc_by_step": cell_acc_by_step,
        "num_solved_by_step": num_solved_by_step,
        "parse_failed_by_step": parse_failed_by_step,
    }


def resolve_output_paths(args: argparse.Namespace, runtime_model_name: str) -> Tuple[str, str]:
    model_label = runtime_model_name.split("/")[-1]
    source_label = args.source_model_label or Path(args.prepared_prefixes_path).stem
    run_dir = Path("runs") / "zebralogic" / model_label
    run_dir.mkdir(parents=True, exist_ok=True)

    output_path = args.output_path or str(
        run_dir
        / (
            f"{model_label}_vllm_zebralogic_progressive_prefill_force_answer_"
            f"from_{source_label}.json"
        )
    )
    summary_output_path = args.summary_output_path or str(
        run_dir
        / (
            f"{model_label}_vllm_zebralogic_progressive_prefill_force_answer_"
            f"from_{source_label}_summary.txt"
        )
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_output_path).parent.mkdir(parents=True, exist_ok=True)
    return output_path, summary_output_path


def main() -> None:
    args = parse_args()
    if args.force_answer_max_tokens <= 0:
        raise ValueError("--force-answer-max-tokens must be a positive integer.")
    if args.num_progressive_steps <= 0:
        raise ValueError("--num-progressive-steps must be a positive integer.")
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be a positive integer.")
    if args.sample_idx_offset < 0:
        raise ValueError("--sample-idx-offset must be >= 0.")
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
        system_message = SystemContent.new().with_reasoning_effort(effort_map[effort_key])
        sampling_params = SamplingParams(
            stop_token_ids=stop_token_ids,
            **sampling_kwargs,
        )
    else:
        encoding = None
        system_message = None
        sampling_params = SamplingParams(**sampling_kwargs)

    full_test_df = load_zebra_logic(args.split, dataset_path=args.dataset_path)
    selected_sizes, selected_test_df = resolve_selected_sizes(
        full_test_df,
        args.selected_sizes,
    )
    print("selected sizes:\n" + "\n".join(selected_sizes))

    private_solutions = load_private_solutions(args.private_split, dataset_path=args.private_dataset_path)

    max_model_len = infer_max_model_len(llm, tokenizer)
    max_force_answer_input_tokens = None
    if max_model_len is not None:
        max_force_answer_input_tokens = max(max_model_len - sampling_params.max_tokens, 0)
        if max_force_answer_input_tokens <= 0:
            raise ValueError(
                "Invalid token budget for force-answer prompts: "
                f"max_model_len={max_model_len}, "
                f"generation_max_tokens={sampling_params.max_tokens}."
            )

    unique_prompt_payloads: List[Any] = []
    prompt_to_index: Dict[str, int] = {}
    expanded_rows: List[Dict[str, Any]] = []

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
        # Force-answer includes a true step0 run with empty reasoning prefix.
        progressive_solutions = ["", *progressive_solutions]
        progressive_solution_tokens = [0, *progressive_solution_tokens]

        prompt = generate_prompt(curr, args.prompt_path)
        if is_target_gpt_oss:
            base_prompt = build_gpt_oss_base_prompt_text(prompt, encoding, system_message)
        else:
            base_prompt = maybe_apply_thinking_chat_template(tokenizer, prompt)

        for step_idx, partial_reasoning in enumerate(progressive_solutions, start=0):
            if is_target_gpt_oss:
                (
                    force_answer_prompt,
                    used_reasoning,
                    force_answer_input_tokens,
                    trimmed_reasoning_tokens,
                    was_truncated_to_fit,
                ) = build_gpt_oss_force_answer_prompt_with_budget(
                    tokenizer,
                    base_prompt,
                    partial_reasoning,
                    max_input_tokens=max_force_answer_input_tokens,
                )
                prompt_key = force_answer_prompt
                payload = {"prompt": force_answer_prompt}
            else:
                (
                    force_answer_prompt,
                    used_reasoning,
                    force_answer_input_tokens,
                    trimmed_reasoning_tokens,
                    was_truncated_to_fit,
                ) = build_force_answer_prompt_with_budget(
                    tokenizer,
                    base_prompt,
                    partial_reasoning,
                    model_name=runtime["model_name"],
                    max_input_tokens=max_force_answer_input_tokens,
                )
                prompt_key = force_answer_prompt
                payload = force_answer_prompt

            inference_index = prompt_to_index.get(prompt_key)
            reused_generation = inference_index is not None
            if inference_index is None:
                inference_index = len(unique_prompt_payloads)
                unique_prompt_payloads.append(payload)
                prompt_to_index[prompt_key] = inference_index

            expanded_rows.append(
                {
                    "curr": curr,
                    "step_idx": step_idx,
                    "num_steps": args.num_progressive_steps,
                    "base_prompt": base_prompt,
                    "source_reasoning": prepared_item.get("full_solution", "") or "",
                    "source_reasoning_tokens": prepared_item.get("full_solution_tokens", 0),
                    "original_partial_reasoning": partial_reasoning,
                    "original_partial_reasoning_tokens": (
                        progressive_solution_tokens[step_idx]
                        if step_idx < len(progressive_solution_tokens)
                        else None
                    ),
                    "used_reasoning": used_reasoning,
                    "force_answer_input_tokens": force_answer_input_tokens,
                    "trimmed_reasoning_tokens": trimmed_reasoning_tokens,
                    "was_truncated_to_fit": was_truncated_to_fit,
                    "inference_index": inference_index,
                    "reused_generation": reused_generation,
                }
            )

    start_time = time.perf_counter()
    outputs = llm.generate(unique_prompt_payloads, sampling_params)

    records = []
    for row in expanded_rows:
        curr = row["curr"]
        output_object = outputs[row["inference_index"]]
        if curr["id"] not in private_solutions:
            raise KeyError(f"Missing private solution for puzzle id={curr['id']}")

        for sample_pos, sample_output in enumerate(output_object.outputs):
            sample_idx = args.sample_idx_offset + sample_pos + 1
            if is_target_gpt_oss:
                raw_output, dropped_tail_tokens = safe_decode_utf8_token_ids(
                    encoding, sample_output.token_ids
                )
                if dropped_tail_tokens > 0:
                    print(
                        "[warn] Trimmed trailing tokens for UTF-8 decode: "
                        f"id={curr['id']} step={row['step_idx']} sample={sample_idx} "
                        f"dropped={dropped_tail_tokens}"
                    )
                final_text = raw_output
                prediction_table = extract_prediction_table(final_text)
                output_tokens = len(sample_output.token_ids)
                stored_model_output = (
                    GPT_OSS_ANALYSIS_MARKER + row["used_reasoning"]
                    if row["used_reasoning"]
                    else GPT_OSS_ANALYSIS_MARKER
                )
            else:
                raw_output = sample_output.text
                final_text = raw_output
                prediction_table = extract_prediction_table(raw_output)
                output_tokens = count_tokens(tokenizer, raw_output)
                stored_model_output = row["used_reasoning"].strip()
                if stored_model_output:
                    stored_model_output += "\n</think>"
                else:
                    stored_model_output = "</think>"

            gold_solution = build_solution_table_from_solution(private_solutions[curr["id"]])
            score = score_prediction(gold_solution, prediction_table or {})

            records.append(
                {
                    "id": curr["id"],
                    "size": curr["size"],
                    "step_idx": row["step_idx"],
                    "num_steps": row["num_steps"],
                    "sample_idx": sample_idx,
                    "model_input": row["base_prompt"],
                    "model_output": stored_model_output,
                    "final_output": final_text,
                    "force_answer_input": output_object.prompt,
                    "force_answer_output": raw_output,
                    "source_reasoning": row["source_reasoning"],
                    "source_reasoning_tokens": row["source_reasoning_tokens"],
                    "original_partial_reasoning": row["original_partial_reasoning"],
                    "original_partial_reasoning_tokens": row[
                        "original_partial_reasoning_tokens"
                    ],
                    "used_reasoning": row["used_reasoning"],
                    "used_reasoning_tokens": count_tokens(tokenizer, row["used_reasoning"]),
                    "pred_solution": prediction_table,
                    "gold_solution": gold_solution,
                    "parse_failed": prediction_table is None,
                    "correct_cells": score["correct_cells"],
                    "total_cells": score["total_cells"],
                    "solved": score["solved"],
                    "input_tokens": row["force_answer_input_tokens"],
                    "output_tokens": output_tokens,
                    "force_answer_input_tokens": row["force_answer_input_tokens"],
                    "trimmed_reasoning_tokens": row["trimmed_reasoning_tokens"],
                    "was_truncated_to_fit": row["was_truncated_to_fit"],
                    "reused_generation": row["reused_generation"],
                }
            )

    elapsed_seconds = time.perf_counter() - start_time
    progressive_summary = summarize_progressive_records(records, args.num_progressive_steps)
    output_path, summary_output_path = resolve_output_paths(args, runtime["model_name"])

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
        "run_mode": "progressive_prefill_force_answer",
        "decode_mode": args.decode_mode,
        "reasoning_effort": args.reasoning_effort if is_target_gpt_oss else None,
        "sampling_params": sampling_kwargs,
        "force_answer_sampling_params": sampling_kwargs,
        "num_samples": args.num_samples,
        "sample_idx_offset": args.sample_idx_offset,
        "force_answer_max_tokens": args.force_answer_max_tokens,
        "prepared_prefixes_path": str(Path(args.prepared_prefixes_path).resolve()),
        "source_model_label": args.source_model_label,
        "num_progressive_steps": args.num_progressive_steps,
        "progressive": progressive_summary,
        "timing": build_timing_metadata(start_time, start_time + elapsed_seconds),
    }

    save_res(records, output_path, metadata=metadata)

    size_metrics, overall_metrics = aggregate_metrics(records, elapsed_seconds)
    for size in selected_sizes:
        print(format_size_summary(size, size_metrics.get(size, build_empty_size_metrics())))

    header_lines = [
        "run_mode=progressive_prefill_force_answer",
        f"prepared_prefixes_path={metadata['prepared_prefixes_path']}",
        f"source_model_label={args.source_model_label}",
        f"num_progressive_steps={args.num_progressive_steps}",
        f"reasoning_effort={args.reasoning_effort if is_target_gpt_oss else 'n/a'}",
        f"temperature={runtime['sampling_kwargs'].get('temperature', args.temperature)}",
        f"top_p={runtime['sampling_kwargs'].get('top_p', args.top_p)}",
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
