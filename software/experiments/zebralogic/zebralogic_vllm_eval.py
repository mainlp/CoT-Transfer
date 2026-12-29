import argparse
import os
import sys
import time
from pathlib import Path
from typing import List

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
from software.core.zebralogic_common import (
    DEFAULT_DATASET_CONFIG,
    DEFAULT_DATASET_NAME,
    aggregate_metrics,
    build_args_path_parts,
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
    "Based on the reasoning so far, the final solution JSON format is {"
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


def build_continue_prompt(base_prompt: str, *, model_name: str) -> str:
    continue_prompt = base_prompt + build_model_thinking_prefill(
        model_name=model_name,
        partial_reasoning="",
        close_thinking=False,
    )
    validate_thinking_prefill_input(continue_prompt, "continue")
    return continue_prompt


def build_force_answer_prompt_with_budget(
    tokenizer: object,
    continue_prompt: str,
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
    fixed_prompt = continue_prompt + forced_suffix
    fixed_tokens = count_tokens(tokenizer, fixed_prompt)

    if max_input_tokens is not None and fixed_tokens > max_input_tokens:
        raise ValueError(
            "Prompt scaffold already exceeds the input token budget: "
            f"fixed_tokens={fixed_tokens}, max_input_tokens={max_input_tokens}."
        )

    model_input = (
        continue_prompt
        + build_model_thinking_prefill(
            model_name=model_name,
            partial_reasoning=continued_reasoning,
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
        return model_input, continued_reasoning, input_tokens, 0, False

    sentences = split_text_into_sentences(tokenizer, continued_reasoning)
    if not sentences:
        validate_thinking_prefill_input(
            fixed_prompt,
            "force_answer",
            forced_answer_prefix=FORCED_ANSWER_PREFIX,
        )
        return fixed_prompt, "", fixed_tokens, 0, True

    candidate_sentences = list(sentences)
    original_reasoning_tokens = count_tokens(tokenizer, continued_reasoning)
    while candidate_sentences:
        candidate_sentences.pop()
        candidate_reasoning = " ".join(candidate_sentences).strip()
        model_input = (
            continue_prompt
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


def load_model(args):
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
    sampling_params_map = {}
    if args.run_mode == "stop":
        primary_sampling_kwargs["stop"] = merge_stop_strings(
            primary_sampling_kwargs.get("stop"),
            ["</think>"],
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

    sampling_params_map["primary"] = SamplingParams(**primary_sampling_kwargs)
    if force_answer_runtime is not None:
        sampling_params_map["force_answer"] = SamplingParams(
            **force_answer_runtime["sampling_kwargs"]
        )
    tokenizer = transformers.AutoTokenizer.from_pretrained(runtime["model_load_path"])
    return (llm, sampling_params_map), tokenizer, runtime, force_answer_runtime


def batch_inference(llm, sampling_params, inference_batch):
    outputs = llm.generate(inference_batch, sampling_params)
    response_batch = []
    prediction_table_batch = []
    for output in outputs:
        generated_text = output.outputs[0].text
        response_batch.append(generated_text)
        prediction_table_batch.append(
            extract_prediction_table(generated_text, strip_thinking=True)
        )
    return prediction_table_batch, response_batch


def get_token_length(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


@torch.no_grad()
def eval_zebra(
    model,
    tokenizer,
    test_df,
    output_path,
    private_split: str,
    private_dataset_path: str | None,
    prompt_path: str,
    model_name: str,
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
    inference_batches = []

    for curr in test_df:
        prompt = generate_prompt(curr, prompt_path)
        inference_batches.append(maybe_apply_thinking_chat_template(tokenizer, prompt))

    records = []
    if run_mode == "full":
        prediction_table_batch, response_batch = batch_inference(
            llm, primary_sampling_params, inference_batches
        )
        for idx, curr in enumerate(test_df):
            prediction_table = prediction_table_batch[idx]
            if curr["id"] not in private_solutions:
                raise KeyError(f"Missing private solution for puzzle id={curr['id']}")
            gold_solution = build_solution_table_from_solution(
                private_solutions[curr["id"]]
            )
            score = score_prediction(gold_solution, prediction_table or {})
            records.append(
                {
                    "id": curr["id"],
                    "size": curr["size"],
                    "model_input": inference_batches[idx],
                    "model_output": response_batch[idx],
                    "pred_solution": prediction_table,
                    "gold_solution": gold_solution,
                    "parse_failed": prediction_table is None,
                    "correct_cells": score["correct_cells"],
                    "total_cells": score["total_cells"],
                    "solved": score["solved"],
                    "input_tokens": get_token_length(tokenizer, inference_batches[idx]),
                    "output_tokens": get_token_length(tokenizer, response_batch[idx]),
                }
            )
    else:
        if force_answer_sampling_params is None:
            raise ValueError("Missing force-answer sampling params in stop mode.")

        max_model_len = infer_max_model_len(llm, tokenizer)
        max_force_answer_input_tokens = None
        if max_model_len is not None:
            max_force_answer_input_tokens = (
                max_model_len
                - force_answer_sampling_params.max_tokens
            )
            if max_force_answer_input_tokens <= 0:
                raise ValueError(
                    "Invalid token budget for force-answer prompts: "
                    f"max_model_len={max_model_len}, "
                    f"generation_max_tokens={force_answer_sampling_params.max_tokens}."
                )

        continue_outputs = llm.generate(inference_batches, primary_sampling_params)
        force_answer_prompts = []
        force_answer_meta = []
        for idx, output_object in enumerate(continue_outputs):
            continued_reasoning = output_object.outputs[0].text
            continue_prompt = build_continue_prompt(
                inference_batches[idx],
                model_name=model_name,
            )
            (
                force_answer_prompt,
                used_continued_reasoning,
                force_answer_input_tokens,
                trimmed_reasoning_tokens,
                was_truncated_to_fit,
            ) = build_force_answer_prompt_with_budget(
                tokenizer,
                continue_prompt,
                continued_reasoning,
                model_name=model_name,
                max_input_tokens=max_force_answer_input_tokens,
            )
            force_answer_prompts.append(force_answer_prompt)
            force_answer_meta.append(
                {
                    "curr": test_df[idx],
                    "continue_input": continue_prompt,
                    "continue_input_tokens": count_tokens(tokenizer, continue_prompt),
                    "continue_output": continued_reasoning,
                    "continued_reasoning": used_continued_reasoning,
                    "force_answer_input_tokens": force_answer_input_tokens,
                    "trimmed_reasoning_tokens": trimmed_reasoning_tokens,
                    "was_truncated_to_fit": was_truncated_to_fit,
                }
            )

        force_answer_outputs = llm.generate(
            force_answer_prompts,
            force_answer_sampling_params,
        )
        for output_object, meta in zip(force_answer_outputs, force_answer_meta):
            curr = meta["curr"]
            continuation = output_object.outputs[0].text
            prediction_table = extract_prediction_table(continuation, strip_thinking=True)
            if curr["id"] not in private_solutions:
                raise KeyError(f"Missing private solution for puzzle id={curr['id']}")
            gold_solution = build_solution_table_from_solution(
                private_solutions[curr["id"]]
            )
            score = score_prediction(gold_solution, prediction_table or {})
            stored_reasoning_output = meta["continued_reasoning"].strip()
            if stored_reasoning_output:
                stored_reasoning_output += "\n</think>"
            else:
                stored_reasoning_output = "</think>"
            records.append(
                {
                    "id": curr["id"],
                    "size": curr["size"],
                    "model_input": meta["continue_input"],
                    "model_output": stored_reasoning_output,
                    "force_answer_input": output_object.prompt,
                    "force_answer_output": continuation,
                    "pred_solution": prediction_table,
                    "gold_solution": gold_solution,
                    "parse_failed": prediction_table is None,
                    "correct_cells": score["correct_cells"],
                    "total_cells": score["total_cells"],
                    "solved": score["solved"],
                    "input_tokens": meta["continue_input_tokens"],
                    "output_tokens": (
                        count_tokens(tokenizer, meta["continued_reasoning"])
                        + count_tokens(tokenizer, continuation)
                    ),
                    "continue_input_tokens": meta["continue_input_tokens"],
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
    parser.add_argument("--model", "-m", type=str, default="Qwen/Qwen3-4B-Thinking-2507")
    parser.add_argument("--max_tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--min_p", type=float, default=None)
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

    model, tokenizer, runtime, force_answer_runtime = load_model(args)

    path_parts = build_args_path_parts(
        model_name=args.model,
        selected_sizes=args.selected_sizes,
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
        prompt_path=args.prompt_path,
        model_name=runtime["model_name"],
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
        save_run_summary(size_metrics, overall_metrics, summary_output_path)

    print(
        f"overall: puzzles={overall_metrics['total_puzzles']}, "
        f"puzzle_acc={overall_metrics['puzzle_acc']:.4f}, "
        f"cell_acc={overall_metrics['cell_acc']:.4f}"
    )
    print(f"results saved to {output_path}")
    if summary_output_path:
        print(f"summary saved to {summary_output_path}")


if __name__ == "__main__":
    main()
