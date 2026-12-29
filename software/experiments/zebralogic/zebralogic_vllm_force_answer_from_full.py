import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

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
    resolve_reasoning_source_format,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract reasoning from a full Zebralogic run JSON, then directly run "
            "force-answer. No stop-at-think stage is used."
        )
    )
    parser.add_argument("--model", type=str, required=True)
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
    parser.add_argument(
        "--force-answer-max-tokens",
        type=int,
        default=2048,
    )
    parser.add_argument(
        "--source-results-path",
        type=str,
        default=None,
        help="Path to a full-mode run JSON used to extract reasoning.",
    )
    parser.add_argument(
        "--source-field",
        type=str,
        default="model_output",
        help="Field in source records used to extract reasoning.",
    )
    parser.add_argument(
        "--source-format",
        type=str,
        choices=["auto", "deepseek", "gpt-oss"],
        default="auto",
    )
    parser.add_argument("--source-model-label", type=str, default=None)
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


def resolve_source_results_path(args: argparse.Namespace, model_name: str) -> str:
    if args.source_results_path:
        return args.source_results_path
    model_label = model_name.split("/")[-1]
    return str(
        Path("runs")
        / "zebralogic"
        / model_label
        / f"{model_label}_vllm_zebralogic_eval_results.json"
    )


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


def load_reasoning_map(
    source_results_path: str,
    source_field: str,
    source_format: str,
) -> Dict[str, str]:
    with open(source_results_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    records = payload.get("records", [])
    reasoning_map: Dict[str, str] = {}

    for item in records:
        puzzle_id = item.get("id")
        if puzzle_id is None:
            continue

        source_text = item.get(source_field)
        if source_text is None and source_field == "output":
            source_text = item.get("model_output")
        if source_text is None:
            source_text = item.get("model_output")
        if source_text is None:
            source_text = ""

        if source_format == "gpt-oss":
            reasoning_text, _ = extract_gpt_oss_analysis_prefix(source_text)
        else:
            reasoning_text, _ = extract_reasoning_prefix(source_text)

        reasoning_map[str(puzzle_id)] = (reasoning_text or "").strip()

    return reasoning_map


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


def main() -> None:
    args = parse_args()
    if args.force_answer_max_tokens <= 0:
        raise ValueError("--force-answer-max-tokens must be a positive integer.")
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be a positive integer.")
    if args.sample_idx_offset < 0:
        raise ValueError("--sample-idx-offset must be >= 0.")
    if args.gpu_memory_utilization is None and args.gpu_util is not None:
        args.gpu_memory_utilization = float(args.gpu_util)

    source_results_path = resolve_source_results_path(args, args.model)
    if not Path(source_results_path).exists():
        raise FileNotFoundError(
            "Could not find source full results JSON for force-answer-from-full: "
            f"{source_results_path}"
        )

    source_format = resolve_reasoning_source_format(
        requested_source_format=args.source_format,
        source_model_label=args.source_model_label,
        source_results_path=source_results_path,
    )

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

    reasoning_map = load_reasoning_map(
        source_results_path=source_results_path,
        source_field=args.source_field,
        source_format=source_format,
    )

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

    prompt_payloads = []
    prompt_meta = []

    for curr in selected_test_df:
        puzzle_id = str(curr["id"])
        source_reasoning = reasoning_map.get(puzzle_id, "")
        prompt = generate_prompt(curr, args.prompt_path)

        if is_target_gpt_oss:
            base_prompt = build_gpt_oss_base_prompt_text(prompt, encoding, system_message)
            (
                force_answer_prompt,
                used_reasoning,
                force_answer_input_tokens,
                trimmed_reasoning_tokens,
                was_truncated_to_fit,
            ) = build_gpt_oss_force_answer_prompt_with_budget(
                tokenizer,
                base_prompt,
                source_reasoning,
                max_input_tokens=max_force_answer_input_tokens,
            )
            prompt_payloads.append({"prompt": force_answer_prompt})
            prompt_meta.append(
                {
                    "curr": curr,
                    "base_prompt": base_prompt,
                    "source_reasoning": source_reasoning,
                    "used_reasoning": used_reasoning,
                    "force_answer_input_tokens": force_answer_input_tokens,
                    "trimmed_reasoning_tokens": trimmed_reasoning_tokens,
                    "was_truncated_to_fit": was_truncated_to_fit,
                }
            )
        else:
            base_prompt = maybe_apply_thinking_chat_template(tokenizer, prompt)
            (
                force_answer_prompt,
                used_reasoning,
                force_answer_input_tokens,
                trimmed_reasoning_tokens,
                was_truncated_to_fit,
            ) = build_force_answer_prompt_with_budget(
                tokenizer,
                base_prompt,
                source_reasoning,
                model_name=runtime["model_name"],
                max_input_tokens=max_force_answer_input_tokens,
            )
            prompt_payloads.append(force_answer_prompt)
            prompt_meta.append(
                {
                    "curr": curr,
                    "base_prompt": base_prompt,
                    "source_reasoning": source_reasoning,
                    "used_reasoning": used_reasoning,
                    "force_answer_input_tokens": force_answer_input_tokens,
                    "trimmed_reasoning_tokens": trimmed_reasoning_tokens,
                    "was_truncated_to_fit": was_truncated_to_fit,
                }
            )

    start_time = time.perf_counter()
    outputs = llm.generate(prompt_payloads, sampling_params)

    records = []
    for output_object, meta in zip(outputs, prompt_meta):
        curr = meta["curr"]
        if curr["id"] not in private_solutions:
            raise KeyError(f"Missing private solution for puzzle id={curr['id']}")

        for sample_pos, sample_output in enumerate(output_object.outputs):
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

            gold_solution = build_solution_table_from_solution(private_solutions[curr["id"]])
            score = score_prediction(gold_solution, prediction_table or {})

            records.append(
                {
                    "id": curr["id"],
                    "size": curr["size"],
                    "sample_idx": sample_idx,
                    "model_input": meta["base_prompt"],
                    "model_output": stored_model_output,
                    "final_output": final_text,
                    "force_answer_input": output_object.prompt,
                    "force_answer_output": raw_output,
                    "source_reasoning": meta["source_reasoning"],
                    "used_reasoning": meta["used_reasoning"],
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
                }
            )

    elapsed_seconds = time.perf_counter() - start_time

    model_label = runtime["model_name"].split("/")[-1]
    run_dir = Path("runs") / "zebralogic" / model_label
    run_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_path or str(
        run_dir / f"{model_label}_vllm_zebralogic_prefill_from_full_force_answer.json"
    )
    summary_output_path = args.summary_output_path or str(
        run_dir / f"{model_label}_vllm_zebralogic_prefill_from_full_force_answer_summary.txt"
    )

    output_parent = Path(output_path).parent
    output_parent.mkdir(parents=True, exist_ok=True)
    Path(summary_output_path).parent.mkdir(parents=True, exist_ok=True)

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
        "run_mode": "force_answer_from_full",
        "decode_mode": args.decode_mode,
        "reasoning_effort": args.reasoning_effort if is_target_gpt_oss else None,
        "sampling_params": sampling_kwargs,
        "force_answer_sampling_params": sampling_kwargs,
        "num_samples": args.num_samples,
        "sample_idx_offset": args.sample_idx_offset,
        "force_answer_max_tokens": args.force_answer_max_tokens,
        "source_results_path": str(Path(source_results_path).resolve()),
        "source_field": args.source_field,
        "source_format": source_format,
        "source_model_label": args.source_model_label,
        "timing": build_timing_metadata(start_time, start_time + elapsed_seconds),
    }

    save_res(
        records,
        output_path,
        metadata=metadata,
    )

    size_metrics, overall_metrics = aggregate_metrics(records, elapsed_seconds)
    for size in selected_sizes:
        print(format_size_summary(size, size_metrics.get(size, build_empty_size_metrics())))

    save_run_summary(
        size_metrics,
        overall_metrics,
        summary_output_path,
        header_lines=[
            "run_mode=force_answer_from_full",
            f"source_results_path={metadata['source_results_path']}",
            f"source_format={source_format}",
            f"source_field={args.source_field}",
            f"reasoning_effort={args.reasoning_effort if is_target_gpt_oss else 'n/a'}",
            (
                f"temperature={runtime['sampling_kwargs'].get('temperature', args.temperature)}"
            ),
            f"top_p={runtime['sampling_kwargs'].get('top_p', args.top_p)}",
        ],
    )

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
