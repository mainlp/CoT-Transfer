import argparse
import os
import sys
import time
from pathlib import Path
from typing import List

import torch
import transformers

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software.core.aime_vllm_common import (
    build_timing_metadata,
    count_tokens,
    get_default_config_path,
    resolve_sampling_settings,
    split_text_into_sentences,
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
    build_args_path_parts,
    build_empty_size_metrics,
    build_solution_table_from_solution,
    extract_prediction_table,
    extract_text_after_final_channel,
    format_size_summary,
    generate_prompt,
    get_default_prompt_path,
    load_private_solutions,
    load_zebra_logic,
    resolve_selected_sizes,
    save_res,
    save_run_summary,
    score_prediction,
)


Conversation = None
LLM = None
Message = None
REASONING_EFFORT_MAP = {}
Role = None
SamplingParams = None
SystemContent = None
encoding = None
stop_token_ids = None

FORCED_ANSWER_PREFIX = (
    "Based on the reasoning so far, the final solution JSON format is {"
)


def build_system_message(reasoning_effort: str):
    effort_key = reasoning_effort.strip().lower()
    if effort_key not in REASONING_EFFORT_MAP:
        raise ValueError(
            f"Invalid --reasoning_effort={reasoning_effort!r}. "
            "Use one of: low, medium, high."
        )
    return SystemContent.new().with_reasoning_effort(REASONING_EFFORT_MAP[effort_key])


def merge_stop_strings(existing_stop, extra_stops: List[str]) -> List[str]:
    merged: List[str] = []
    if isinstance(existing_stop, str):
        merged.append(existing_stop)
    elif isinstance(existing_stop, list):
        merged.extend(str(each) for each in existing_stop if each)

    for each in extra_stops:
        if each and each not in merged:
            merged.append(each)
    return merged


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


def build_prompt_token_ids(prompt: str, harmony_encoding, system_message) -> List[int]:
    convo = Conversation.from_messages(
        [
            Message.from_role_and_content(Role.SYSTEM, system_message),
            Message.from_role_and_content(Role.USER, prompt),
        ]
    )
    return harmony_encoding.render_conversation_for_completion(convo, Role.ASSISTANT)


def build_eval_prompt_text(prompt: str, harmony_encoding, system_message) -> str:
    return harmony_encoding.decode_utf8(
        build_prompt_token_ids(prompt, harmony_encoding, system_message)
    )


def build_force_answer_prompt(base_prompt_text: str, partial_analysis: str) -> str:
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


def build_force_answer_prompt_with_budget(
    tokenizer: object,
    base_prompt_text: str,
    partial_analysis: str,
    *,
    max_input_tokens: int | None,
) -> tuple[str, str, int, int, bool]:
    fixed_prompt = build_force_answer_prompt(base_prompt_text, "")
    fixed_tokens = count_tokens(tokenizer, fixed_prompt)
    if max_input_tokens is not None and fixed_tokens > max_input_tokens:
        raise ValueError(
            "Prompt scaffold already exceeds the input token budget: "
            f"fixed_tokens={fixed_tokens}, max_input_tokens={max_input_tokens}."
        )

    prompt_text = build_force_answer_prompt(base_prompt_text, partial_analysis)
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
        prompt_text = build_force_answer_prompt(base_prompt_text, candidate_analysis)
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


def load_model(args, stop_ids):
    runtime = resolve_sampling_settings(
        config_path=args.config,
        model_name=args.model,
        decode_mode=args.decode_mode,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
    )
    llm = LLM(
        model=runtime["model_load_path"],
        gpu_memory_utilization=runtime["gpu_memory_utilization"],
        tensor_parallel_size=runtime["tensor_parallel_size"],
        enable_prefix_caching=args.enable_prefix_caching,
    )

    primary_sampling_kwargs = dict(runtime["sampling_kwargs"])
    force_answer_runtime = None
    if args.run_mode == "stop":
        primary_sampling_kwargs["stop"] = merge_stop_strings(
            primary_sampling_kwargs.get("stop"),
            ["</think>", GPT_OSS_FINAL_BRIDGE_MARKER],
        )
        force_answer_runtime = resolve_sampling_settings(
            config_path=args.config,
            model_name=runtime["model_name"],
            decode_mode=args.decode_mode,
            max_tokens=args.force_answer_max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size,
        )

    sampling_params_map = {
        "primary": SamplingParams(
            stop_token_ids=stop_ids,
            **primary_sampling_kwargs,
        )
    }
    if force_answer_runtime is not None:
        sampling_params_map["force_answer"] = SamplingParams(
            stop_token_ids=stop_ids,
            **force_answer_runtime["sampling_kwargs"],
        )

    return (llm, sampling_params_map), runtime, force_answer_runtime


def batch_inference_full(llm, sampling_params, prompts_with_meta, harmony_encoding):
    prompt_payloads = [{"prompt": each["prompt_text"]} for each in prompts_with_meta]
    outputs = llm.generate(prompt_payloads, sampling_params)
    raw_output_batch = []
    final_output_batch = []
    prediction_table_batch = []
    output_token_count_batch = []

    for output in outputs:
        generated = output.outputs[0]
        output_text = harmony_encoding.decode_utf8(generated.token_ids)
        final_text = extract_text_after_final_channel(output_text)
        raw_output_batch.append(output_text)
        final_output_batch.append(final_text)
        prediction_table_batch.append(extract_prediction_table(final_text))
        output_token_count_batch.append(len(generated.token_ids))

    return (
        raw_output_batch,
        final_output_batch,
        prediction_table_batch,
        output_token_count_batch,
    )


@torch.no_grad()
def eval_zebra(
    model,
    tokenizer,
    test_df,
    output_path,
    private_split: str,
    private_dataset_path: str | None,
    harmony_encoding,
    system_message,
    prompt_path: str,
    run_mode: str,
    metadata=None,
):
    llm, sampling_params_map = model
    primary_sampling_params = sampling_params_map["primary"]
    force_answer_sampling_params = sampling_params_map.get("force_answer")

    private_solutions = load_private_solutions(
        private_split,
        dataset_path=private_dataset_path,
    )
    start_time = time.perf_counter()
    prompts_with_meta = []

    for curr in test_df:
        prompt = generate_prompt(curr, prompt_path)
        prompt_text = build_eval_prompt_text(prompt, harmony_encoding, system_message)
        prompts_with_meta.append(
            {
                "curr": curr,
                "prompt": prompt,
                "prompt_text": prompt_text,
                "input_tokens": count_tokens(tokenizer, prompt_text),
            }
        )

    records = []
    if run_mode == "full":
        (
            raw_output_batch,
            final_output_batch,
            prediction_table_batch,
            output_token_count_batch,
        ) = batch_inference_full(
            llm,
            primary_sampling_params,
            prompts_with_meta,
            harmony_encoding,
        )

        for idx, meta in enumerate(prompts_with_meta):
            curr = meta["curr"]
            prediction_table = prediction_table_batch[idx]
            if curr["id"] not in private_solutions:
                raise KeyError(f"Missing private solution for puzzle id={curr['id']}")
            gold_solution = build_solution_table_from_solution(private_solutions[curr["id"]])
            score = score_prediction(gold_solution, prediction_table or {})
            records.append(
                {
                    "id": curr["id"],
                    "size": curr["size"],
                    "model_input": meta["prompt_text"],
                    "model_output": raw_output_batch[idx],
                    "final_output": final_output_batch[idx],
                    "pred_solution": prediction_table,
                    "gold_solution": gold_solution,
                    "parse_failed": prediction_table is None,
                    "correct_cells": score["correct_cells"],
                    "total_cells": score["total_cells"],
                    "solved": score["solved"],
                    "input_tokens": meta["input_tokens"],
                    "output_tokens": output_token_count_batch[idx],
                }
            )
    else:
        if force_answer_sampling_params is None:
            raise ValueError("Missing force-answer sampling params in stop mode.")

        max_model_len = infer_max_model_len(llm, tokenizer)
        max_force_answer_input_tokens = None
        if max_model_len is not None:
            max_force_answer_input_tokens = max(
                max_model_len - force_answer_sampling_params.max_tokens,
                0,
            )
            if max_force_answer_input_tokens <= 0:
                raise ValueError(
                    "Invalid token budget for force-answer prompts: "
                    f"max_model_len={max_model_len}, "
                    f"generation_max_tokens={force_answer_sampling_params.max_tokens}."
                )

        first_pass_payloads = [{"prompt": each["prompt_text"]} for each in prompts_with_meta]
        first_pass_outputs = llm.generate(first_pass_payloads, primary_sampling_params)

        force_answer_prompts = []
        force_answer_meta = []
        for idx, output_object in enumerate(first_pass_outputs):
            first_pass_output = harmony_encoding.decode_utf8(output_object.outputs[0].token_ids)
            partial_analysis, _ = extract_gpt_oss_analysis_prefix(first_pass_output)
            (
                force_answer_prompt,
                used_partial_analysis,
                force_answer_input_tokens,
                trimmed_reasoning_tokens,
                was_truncated_to_fit,
            ) = build_force_answer_prompt_with_budget(
                tokenizer,
                prompts_with_meta[idx]["prompt_text"],
                partial_analysis,
                max_input_tokens=max_force_answer_input_tokens,
            )
            force_answer_prompts.append({"prompt": force_answer_prompt})
            force_answer_meta.append(
                {
                    "curr": prompts_with_meta[idx]["curr"],
                    "model_input": prompts_with_meta[idx]["prompt_text"],
                    "input_tokens": prompts_with_meta[idx]["input_tokens"],
                    "first_pass_output": first_pass_output,
                    "first_pass_output_tokens": len(output_object.outputs[0].token_ids),
                    "force_answer_input": force_answer_prompt,
                    "force_answer_input_tokens": force_answer_input_tokens,
                    "continued_reasoning": used_partial_analysis,
                    "trimmed_reasoning_tokens": trimmed_reasoning_tokens,
                    "was_truncated_to_fit": was_truncated_to_fit,
                }
            )

        force_answer_outputs = llm.generate(force_answer_prompts, force_answer_sampling_params)
        for output_object, meta in zip(force_answer_outputs, force_answer_meta):
            curr = meta["curr"]
            generated = output_object.outputs[0]
            force_answer_raw_output = harmony_encoding.decode_utf8(generated.token_ids)
            final_text = (generated.text or "").strip()
            if not final_text:
                final_text = extract_text_after_final_channel(force_answer_raw_output)
            prediction_table = extract_prediction_table(final_text)

            if curr["id"] not in private_solutions:
                raise KeyError(f"Missing private solution for puzzle id={curr['id']}")
            gold_solution = build_solution_table_from_solution(private_solutions[curr["id"]])
            score = score_prediction(gold_solution, prediction_table or {})

            records.append(
                {
                    "id": curr["id"],
                    "size": curr["size"],
                    "model_input": meta["model_input"],
                    "model_output": meta["first_pass_output"],
                    "final_output": final_text,
                    "force_answer_input": meta["force_answer_input"],
                    "force_answer_output": force_answer_raw_output,
                    "pred_solution": prediction_table,
                    "gold_solution": gold_solution,
                    "parse_failed": prediction_table is None,
                    "correct_cells": score["correct_cells"],
                    "total_cells": score["total_cells"],
                    "solved": score["solved"],
                    "input_tokens": meta["input_tokens"],
                    "output_tokens": (
                        meta["first_pass_output_tokens"] + len(generated.token_ids)
                    ),
                    "force_answer_input_tokens": meta["force_answer_input_tokens"],
                    "trimmed_reasoning_tokens": meta["trimmed_reasoning_tokens"],
                    "was_truncated_to_fit": meta["was_truncated_to_fit"],
                }
            )

    elapsed_seconds = time.perf_counter() - start_time
    save_res(
        records,
        output_path,
        metadata={
            **(metadata or {}),
            "timing": build_timing_metadata(start_time, start_time + elapsed_seconds),
        },
    )
    return aggregate_metrics(records, elapsed_seconds)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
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
    parser.add_argument("--save_dir", "-s", type=str, default="results")
    parser.add_argument("--output-path", type=str, default=None)
    parser.add_argument("--summary-output-path", type=str, default=None)
    parser.add_argument("--prompt-path", type=str, default=get_default_prompt_path())
    parser.add_argument("--gpu_util", "-gu", type=str, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    parser.add_argument("--model", "-m", type=str, default="openai/gpt-oss-20b")
    parser.add_argument("--max_tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--min_p", type=float, default=None)
    parser.add_argument("--reasoning_effort", type=str, default="medium")
    parser.add_argument(
        "--run-mode",
        type=str,
        choices=["full", "stop"],
        default="full",
    )
    parser.add_argument(
        "--force-answer-max-tokens",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_tokens is not None and args.max_tokens <= 0:
        raise ValueError("--max_tokens must be a positive integer.")
    if args.force_answer_max_tokens <= 0:
        raise ValueError("--force-answer-max-tokens must be a positive integer.")
    if args.gpu_memory_utilization is None and args.gpu_util is not None:
        args.gpu_memory_utilization = float(args.gpu_util)

    system_message = build_system_message(args.reasoning_effort)
    model, runtime, force_answer_runtime = load_model(args, stop_token_ids)
    tokenizer = transformers.AutoTokenizer.from_pretrained(runtime["model_load_path"])

    path_parts = build_args_path_parts(
        model_name=args.model,
        selected_sizes=args.selected_sizes,
        reasoning_effort=args.reasoning_effort,
    )
    save_result_dir = os.path.join(args.save_dir, "/".join(path_parts))
    file_prefix = "-".join(path_parts)
    time_str = time.strftime("%m-%d_%H-%M", time.localtime())
    default_summary_output_path = os.path.join(
        args.save_dir,
        "summary",
        f"{file_prefix}_{time_str}_summary.txt",
    )

    if args.output_path:
        output_path = args.output_path
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        summary_output_path = args.summary_output_path
        if summary_output_path:
            summary_dir = os.path.dirname(summary_output_path)
            if summary_dir:
                os.makedirs(summary_dir, exist_ok=True)
    else:
        os.makedirs(save_result_dir, exist_ok=True)
        os.makedirs(os.path.join(args.save_dir, "summary"), exist_ok=True)
        output_path = os.path.join(save_result_dir, "all_sizes.json")
        summary_output_path = default_summary_output_path

    full_test_df = load_zebra_logic(args.split, dataset_path=args.dataset_path)
    selected_sizes, selected_test_df = resolve_selected_sizes(
        full_test_df,
        args.selected_sizes,
    )
    print("selected sizes:\n" + "\n".join(selected_sizes))

    size_metrics, overall_metrics = eval_zebra(
        model,
        tokenizer,
        selected_test_df,
        output_path,
        private_split=args.private_split,
        private_dataset_path=args.private_dataset_path,
        harmony_encoding=encoding,
        system_message=system_message,
        prompt_path=args.prompt_path,
        run_mode=args.run_mode,
        metadata={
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
            "run_mode": args.run_mode,
            "decode_mode": args.decode_mode,
            "reasoning_effort": args.reasoning_effort,
            "sampling_params": runtime["sampling_kwargs"],
            "force_answer_sampling_params": (
                force_answer_runtime["sampling_kwargs"]
                if force_answer_runtime is not None
                else None
            ),
            "force_answer_max_tokens": (
                args.force_answer_max_tokens if args.run_mode == "stop" else None
            ),
        },
    )
    for size in selected_sizes:
        print(format_size_summary(size, size_metrics.get(size, build_empty_size_metrics())))

    if summary_output_path:
        save_run_summary(
            size_metrics,
            overall_metrics,
            summary_output_path,
            header_lines=[
                f"run_mode={args.run_mode}",
                f"reasoning_effort={args.reasoning_effort}",
                f"temperature={runtime['sampling_kwargs'].get('temperature', args.temperature)}",
                f"top_p={runtime['sampling_kwargs'].get('top_p', args.top_p)}",
            ],
        )

    print(
        f"overall: puzzles={overall_metrics['total_puzzles']}, "
        f"puzzle_acc={overall_metrics['puzzle_acc']:.4f}, "
        f"cell_acc={overall_metrics['cell_acc']:.4f}"
    )
    print(f"results saved to {output_path}")
    if summary_output_path:
        print(f"summary saved to {summary_output_path}")


if __name__ == "__main__":
    from openai_harmony import (
        Conversation,
        HarmonyEncodingName,
        Message,
        ReasoningEffort,
        Role,
        SystemContent,
        load_harmony_encoding,
    )
    from vllm import LLM, SamplingParams

    REASONING_EFFORT_MAP = {
        "low": ReasoningEffort.LOW,
        "medium": ReasoningEffort.MEDIUM,
        "high": ReasoningEffort.HIGH,
    }
    encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
    stop_token_ids = encoding.stop_tokens_for_assistant_actions()
    main()
