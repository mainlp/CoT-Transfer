import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software.core.aime_vllm_common import (
    DEFAULT_DATASET_NAME,
    DEFAULT_DATASET_SPLIT,
    build_aime_prompt,
    build_default_output_path,
    build_model_thinking_prefill,
    build_progressive_step_payload,
    build_timing_metadata,
    count_tokens,
    extract_last_boxed_answer,
    extract_forced_answer_continuation,
    get_data_path,
    get_default_config_path,
    get_dataset_metadata_name,
    load_data_records,
    load_prepared_progressive_prefixes,
    resolve_path_from_root,
    resolve_sampling_settings,
    strip_text_after_thinking,
    validate_thinking_prefill_input,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AIME 2024-2026 progressive prefill true continuation (single stage)."
    )
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument(
        "--config",
        type=str,
        default=get_default_config_path(),
        help="Path to the model sampling config JSON.",
    )
    parser.add_argument(
        "--decode-mode",
        type=str,
        choices=["config", "greedy"],
        default="config",
    )
    parser.add_argument("--dataset-name", type=str, default=DEFAULT_DATASET_NAME)
    parser.add_argument("--dataset-split", type=str, default=DEFAULT_DATASET_SPLIT)
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=get_data_path("aime_2024_2026_i_ii_unboxed_last.jsonl"),
        help="Optional local .jsonl/.json dataset path. When set, it overrides --dataset-name.",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Stage-1 continue generation max tokens.",
    )
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument("--prepared-prefixes-path", type=str, required=True)
    parser.add_argument(
        "--step0-source-results-path",
        type=str,
        default=None,
        help=(
            "Optional results JSON used to override step 0 partial reasoning. "
            "Typically receiver full-eval output."
        ),
    )
    parser.add_argument("--source-model-label", type=str, default=None)
    parser.add_argument("--num-progressive-steps", type=int, default=10)
    parser.add_argument(
        "--include-zero-step",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to also continue from the zero-step empty reasoning prefix.",
    )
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
    parser.add_argument("--output-path", type=str, default=None)
    return parser.parse_args()


def add_sample_suffix(path: str, *, num_samples: int, sample_idx_offset: int) -> str:
    if num_samples == 1 and sample_idx_offset == 0:
        return path
    start_idx = sample_idx_offset + 1
    end_idx = sample_idx_offset + num_samples
    suffix = f"sample{start_idx}" if start_idx == end_idx else f"sample{start_idx}to{end_idx}"
    source_path = Path(path)
    return str(source_path.with_name(f"{source_path.stem}_{suffix}{source_path.suffix}"))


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


def build_continue_prompt_with_budget(
    tokenizer: object,
    base_prompt: str,
    partial_solution: str,
    *,
    model_name: str,
    ) -> tuple[str, int]:
    model_input = base_prompt + build_model_thinking_prefill(
        model_name=model_name,
        partial_reasoning=partial_solution,
        close_thinking=False,
    )
    return model_input, count_tokens(tokenizer, model_input)


def load_step0_source_result_map(path: str) -> dict[int, dict]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    result_map: dict[int, dict] = {}
    for item in payload.get("results", []):
        problem_idx = item.get("problem_idx")
        if problem_idx is None:
            continue
        if not isinstance(item, dict):
            continue
        result_map[int(problem_idx)] = item

    if not result_map:
        raise ValueError(
            f"No step0 source results found in file: {path}."
        )

    return result_map


def main() -> None:
    args = parse_args()
    start_time = time.time()
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be a positive integer.")
    if args.sample_idx_offset < 0:
        raise ValueError("--sample-idx-offset must be >= 0.")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    continue_runtime = resolve_sampling_settings(
        config_path=args.config,
        model_name=args.model_name,
        decode_mode=args.decode_mode,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
    )

    tokenizer = AutoTokenizer.from_pretrained(continue_runtime["model_load_path"])
    dataset_list = load_data_records(
        dataset_name=args.dataset_name,
        dataset_split=args.dataset_split,
        dataset_path=args.dataset_path,
    )
    prepared_prefix_map = load_prepared_progressive_prefixes(args.prepared_prefixes_path)
    with open(args.prepared_prefixes_path, "r", encoding="utf-8") as handle:
        prepared_payload = json.load(handle)
    variable_num_progressive_steps = bool(
        prepared_payload.get("variable_num_progressive_steps", False)
    )
    allow_problem_subset = bool(prepared_payload.get("allow_problem_subset", False))
    prepared_num_steps = prepared_payload.get("num_progressive_steps")
    if not variable_num_progressive_steps and prepared_num_steps != args.num_progressive_steps:
        raise ValueError(
            f"Prepared prefixes were built with num_progressive_steps={prepared_num_steps}, "
            f"but the run requested {args.num_progressive_steps}."
        )
    prepared_includes_zero_step = bool(
        prepared_payload.get("includes_zero_progressive_step", False)
    )
    step0_source_result_map: dict[int, dict] | None = None
    if args.step0_source_results_path:
        step0_source_result_map = load_step0_source_result_map(
            args.step0_source_results_path
        )

    source_model_label = args.source_model_label
    if source_model_label is None:
        source_model_label = prepared_payload.get("source_tokenizer_name", "source")

    default_output_path = build_default_output_path(
        model_name=continue_runtime["model_name"],
        dataset_name=args.dataset_path or args.dataset_name,
        stem_suffix=(
            f"prefill_progressive{args.num_progressive_steps}_from_{source_model_label}_"
            "continue"
        ),
    )
    output_path = args.output_path or add_sample_suffix(
        default_output_path,
        num_samples=args.num_samples,
        sample_idx_offset=args.sample_idx_offset,
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # 准备LLM参数
    llm_kwargs = {
        "model": continue_runtime["model_load_path"],
        "tensor_parallel_size": continue_runtime["tensor_parallel_size"],
        "gpu_memory_utilization": continue_runtime["gpu_memory_utilization"],
        "enable_prefix_caching": args.enable_prefix_caching,
    }
    
    # 添加模型特定的VLLM配置
    vllm_config = continue_runtime.get("vllm_config", {})
    llm_kwargs.update(vllm_config)
    
    llm = LLM(**llm_kwargs)
    continue_sampling_kwargs = dict(continue_runtime["sampling_kwargs"])
    continue_sampling_params = SamplingParams(
        n=args.num_samples,
        **continue_sampling_kwargs,
    )

    max_model_len = infer_max_model_len(llm, tokenizer)
    max_continue_input_tokens = max_model_len

    continue_prompts = []
    continue_request_meta = []
    copied_step0_results = []
    all_step_indices: set[int] = set()
    attempted_continue_count = 0
    skipped_continue_count = 0
    skipped_continue_due_to_context_count = 0
    selected_problem_count = 0
    for index, sample in enumerate(dataset_list):
        problem_idx = sample.get("problem_idx", index)
        gold = str(sample["answer"])
        prepared_item = prepared_prefix_map.get(problem_idx)
        if prepared_item is None:
            if allow_problem_subset:
                continue
            raise KeyError(
                f"Missing prepared prefixes for problem_idx={problem_idx} in "
                f"{args.prepared_prefixes_path}."
            )
        selected_problem_count += 1
        progressive_solutions = prepared_item.get("progressive_solutions", [])
        full_solution_tokens = prepared_item.get("full_solution_tokens", 0)
        progressive_solution_tokens = prepared_item.get("progressive_solution_tokens", [])
        item_num_steps = prepared_item.get("num_progressive_steps")
        if item_num_steps is None:
            item_num_steps = prepared_item.get("num_steps")
        if item_num_steps is None and variable_num_progressive_steps:
            item_num_steps = len(progressive_solutions) - int(prepared_includes_zero_step)
        if item_num_steps is None:
            item_num_steps = args.num_progressive_steps
        item_num_steps = int(item_num_steps)
        step_payload = build_progressive_step_payload(
            progressive_solutions=progressive_solutions,
            progressive_solution_tokens=progressive_solution_tokens,
            num_progressive_steps=item_num_steps,
            include_zero_step=args.include_zero_step,
            prepared_includes_zero_step=prepared_includes_zero_step,
            allow_variable_num_progressive_steps=variable_num_progressive_steps,
        )
        all_step_indices.update(step_payload.keys())

        base_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": build_aime_prompt(sample["problem"])}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )

        for step_idx, step_info in step_payload.items():
            if step_idx == 0 and step0_source_result_map is not None:
                source_item = step0_source_result_map.get(int(problem_idx))
                if source_item is None:
                    raise KeyError(
                        f"Missing step0 source result for problem_idx={problem_idx} "
                        f"in {args.step0_source_results_path}."
                    )
                source_output = str(
                    source_item.get("output")
                    or source_item.get("continue_output")
                    or source_item.get("continued_reasoning")
                    or ""
                )
                source_input = str(source_item.get("input") or "")
                prediction = source_item.get("predicted_answer")
                if prediction is None:
                    prediction = source_item.get("pred")
                if prediction is None:
                    non_cot_output = strip_text_after_thinking(source_output)
                    if not non_cot_output:
                        non_cot_output = source_output
                    prediction = extract_last_boxed_answer(non_cot_output)
                    if prediction is None:
                        prediction = extract_forced_answer_continuation(non_cot_output)
                is_correct = str(prediction) == gold if prediction is not None else False
                for sample_idx in range(1, args.num_samples + 1):
                    copied_step0_results.append(
                        {
                            "problem_idx": problem_idx,
                            "step_idx": step_idx,
                            "sample_idx": sample_idx + args.sample_idx_offset,
                            "num_steps": item_num_steps,
                            "gold_answer": gold,
                            "predicted_answer": prediction,
                            "is_correct": is_correct,
                            "partial_sol_tokens": step_info["partial_solution_tokens"],
                            "injected_prefix": step_info["partial_solution"],
                            "full_sol_tokens": full_solution_tokens,
                            "continue_input_tokens": (
                                source_item.get("input_tokens")
                                if isinstance(source_item.get("input_tokens"), int)
                                else count_tokens(tokenizer, source_input)
                            ),
                            "continue_was_skipped": False,
                            "continue_skip_reason": None,
                            "input": source_input,
                            "output": source_output,
                        }
                    )
                continue

            partial_solution = step_info["partial_solution"]

            continue_prompt, continue_input_tokens = build_continue_prompt_with_budget(
                tokenizer,
                base_prompt,
                partial_solution,
                model_name=continue_runtime["model_name"],
            )
            base_meta = {
                "problem_idx": problem_idx,
                "gold": gold,
                "step_idx": step_idx,
                "num_steps": item_num_steps,
                "partial_sol_tokens": step_info["partial_solution_tokens"],
                "injected_prefix": partial_solution,
                "full_sol_tokens": full_solution_tokens,
                "continue_input_tokens": continue_input_tokens,
            }
            attempted_continue_count += 1

            should_skip_continue = (
                max_continue_input_tokens is not None
                and continue_input_tokens > max_continue_input_tokens
            )
            if should_skip_continue:
                skipped_continue_count += 1
                skipped_continue_due_to_context_count += 1
                continue

            validate_thinking_prefill_input(continue_prompt, "continue")
            continue_prompts.append(continue_prompt)
            continue_request_meta.append(base_meta)

    continue_outputs = llm.generate(continue_prompts, sampling_params=continue_sampling_params) if continue_prompts else []

    total = selected_problem_count
    correct_by_step: dict[int, int] = {
        step_idx: 0
        for step_idx in sorted(all_step_indices)
    }
    results = list(copied_step0_results)

    for output_object, meta in zip(continue_outputs, continue_request_meta):
        for sample_idx, sampled_output in enumerate(output_object.outputs, start=1):
            continue_output = sampled_output.text
            non_cot_output = strip_text_after_thinking(continue_output)
            prediction = extract_last_boxed_answer(non_cot_output)
            if prediction is None:
                prediction = extract_forced_answer_continuation(non_cot_output)
            is_correct = prediction == meta["gold"]
            if is_correct:
                correct_by_step[meta["step_idx"]] += 1

            results.append(
                {
                    "problem_idx": meta["problem_idx"],
                    "step_idx": meta["step_idx"],
                    "sample_idx": sample_idx + args.sample_idx_offset,
                    "num_steps": meta["num_steps"],
                    "gold_answer": meta["gold"],
                    "predicted_answer": prediction,
                    "is_correct": is_correct,
                    "partial_sol_tokens": meta["partial_sol_tokens"],
                    "injected_prefix": meta["injected_prefix"],
                    "full_sol_tokens": meta["full_sol_tokens"],
                    "continue_input_tokens": meta["continue_input_tokens"],
                    "continue_was_skipped": False,
                    "continue_skip_reason": None,
                    "input": output_object.prompt,
                    "output": continue_output,
                }
            )

    correct_by_step = {
        step_idx: 0
        for step_idx in sorted(all_step_indices)
    }
    for each in results:
        step_idx = int(each.get("step_idx", -1))
        if step_idx not in correct_by_step:
            continue
        if each.get("is_correct"):
            correct_by_step[step_idx] += 1

    total_by_step = {step_idx: 0 for step_idx in sorted(all_step_indices)}
    for each in results:
        step_idx = int(each.get("step_idx", -1))
        if step_idx in total_by_step:
            total_by_step[step_idx] += 1

    accuracy_by_step = {
        step_idx: (
            count / total_by_step.get(step_idx, 1)
            if total_by_step.get(step_idx, 0) > 0
            else 0.0
        )
        for step_idx, count in correct_by_step.items()
    }
    timing = build_timing_metadata(start_time, time.time())
    print("\nAccuracy by step:")
    for step_idx, accuracy in accuracy_by_step.items():
        print(
            f"  step {step_idx}/{args.num_progressive_steps}: "
            f"{correct_by_step[step_idx]}/{total_by_step.get(step_idx, 0)} = {accuracy:.4f}"
        )
    if skipped_continue_count:
        print(
            "Continue skipped due to context overflow: "
            f"{skipped_continue_count}/{attempted_continue_count}"
        )
    print(f"Elapsed: {timing['elapsed_seconds']:.2f}s")

    dataset_metadata_name = get_dataset_metadata_name(
        args.dataset_name,
        args.dataset_path,
    )

    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "model_name": continue_runtime["model_name"],
                "dataset_name": dataset_metadata_name,
                "dataset_split": args.dataset_split,
                "dataset_path": (
                    resolve_path_from_root(args.dataset_path)
                    if args.dataset_path
                    else None
                ),
                "prepared_prefixes_path": args.prepared_prefixes_path,
                "prepared_prefixes_source_results_path": prepared_payload.get("source_results_path"),
                "step0_source_results_path": args.step0_source_results_path,
                "prepared_prefixes_source_field": prepared_payload.get("source_field"),
                "prepared_prefixes_source_format": prepared_payload.get("source_format"),
                "source_model_label": source_model_label,
                "num_progressive_steps": args.num_progressive_steps,
                "prepared_num_progressive_steps": prepared_num_steps,
                "variable_num_progressive_steps": variable_num_progressive_steps,
                "allow_problem_subset": allow_problem_subset,
                "num_samples": args.num_samples,
                "sample_idx_offset": args.sample_idx_offset,
                "includes_zero_progressive_step": 0 in all_step_indices,
                "decode_mode": args.decode_mode,
                "continue_sampling_params": continue_sampling_kwargs,
                "timing": timing,
                "max_model_len": max_model_len,
                "max_continue_input_tokens": max_continue_input_tokens,
                "num_attempted_continue_prompts": attempted_continue_count,
                "num_skipped_continue_prompts": skipped_continue_count,
                "num_skipped_continue_due_to_context": skipped_continue_due_to_context_count,
                "answer_extraction": "Extract last boxed answer from continue output; fallback to leading numeric token.",
                "accuracy_by_step": {
                    f"step_{step_idx}": accuracy
                    for step_idx, accuracy in accuracy_by_step.items()
                },
                "num_correct_by_step": {
                    f"step_{step_idx}": count
                    for step_idx, count in correct_by_step.items()
                },
                "num_total_by_step": {
                    f"step_{step_idx}": count
                    for step_idx, count in total_by_step.items()
                },
                "num_total": total,
                "dataset_num_total": len(dataset_list),
                "selected_problem_count": selected_problem_count,
                "sample_level_num_total": len(results),
                "results": results,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
