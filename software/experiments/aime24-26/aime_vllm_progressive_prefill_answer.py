import argparse
from collections import Counter
import json
import random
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
    extract_forced_answer_continuation,
    get_data_path,
    get_default_config_path,
    get_dataset_metadata_name,
    load_data_records,
    load_prepared_progressive_prefixes,
    resolve_path_from_root,
    resolve_sampling_settings,
    split_text_into_sentences,
    validate_thinking_prefill_input,
)

SEED = 20260429

FORCED_ANSWER_PREFIX = "Based on the reasoning so far, the final answer is: \\boxed{"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AIME progressive prefill evaluation with forced-answer decoding."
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
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-p", type=float, default=None)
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
    parser.add_argument("--prepared-prefixes-path", type=str, required=True)
    parser.add_argument("--skip-missing-prepared-prefixes", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--source-model-label", type=str, default=None)
    parser.add_argument("--num-progressive-steps", type=int, default=10)
    parser.add_argument(
        "--include-zero-step",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--step-indices",
        type=str,
        default=None,
        help="Comma-separated progressive step indices to run, e.g. 0 or 0,5,10.",
    )
    parser.add_argument(
        "--force-answer",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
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


def build_progressive_answer_prompt_with_budget(
    tokenizer: object,
    base_prompt: str,
    partial_solution: str,
    *,
    model_name: str,
    force_answer: bool,
    max_input_tokens: int | None,
) -> tuple[str, str, int, int, bool]:
    if max_input_tokens is None:
        model_input = base_prompt + build_model_thinking_prefill(
            model_name=model_name,
            partial_reasoning=partial_solution,
            close_thinking=True,
            force_answer=force_answer,
        )
        return model_input, partial_solution, count_tokens(tokenizer, model_input), 0, False

    prompt_suffix = build_model_thinking_prefill(
        model_name=model_name,
        partial_reasoning="",
        close_thinking=True,
        force_answer=force_answer,
    )
    fixed_prompt = base_prompt + prompt_suffix
    fixed_tokens = count_tokens(tokenizer, fixed_prompt)
    if fixed_tokens > max_input_tokens:
        raise ValueError(
            "Prompt scaffold already exceeds the input token budget: "
            f"fixed_tokens={fixed_tokens}, max_input_tokens={max_input_tokens}."
        )

    model_input = base_prompt + build_model_thinking_prefill(
        model_name=model_name,
        partial_reasoning=partial_solution,
        close_thinking=True,
        force_answer=force_answer,
    )
    input_tokens = count_tokens(tokenizer, model_input)
    if input_tokens <= max_input_tokens:
        return model_input, partial_solution, input_tokens, 0, False

    sentences = split_text_into_sentences(tokenizer, partial_solution)
    if not sentences:
        model_input = fixed_prompt
        trimmed_reasoning_tokens = count_tokens(tokenizer, partial_solution)
        return model_input, "", count_tokens(tokenizer, model_input), trimmed_reasoning_tokens, True

    candidate_sentences = list(sentences)
    original_reasoning_tokens = count_tokens(tokenizer, partial_solution)
    while candidate_sentences:
        candidate_sentences.pop()
        candidate_reasoning = " ".join(candidate_sentences).strip()
        model_input = base_prompt + build_model_thinking_prefill(
            model_name=model_name,
            partial_reasoning=candidate_reasoning,
            close_thinking=True,
            force_answer=force_answer,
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

    model_input = fixed_prompt
    return model_input, "", count_tokens(tokenizer, model_input), original_reasoning_tokens, True


def main() -> None:
    args = parse_args()
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be a positive integer.")
    if args.sample_idx_offset < 0:
        raise ValueError("--sample-idx-offset must be >= 0.")
    start_time = time.time()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    runtime = resolve_sampling_settings(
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

    tokenizer = AutoTokenizer.from_pretrained(runtime["model_load_path"])
    dataset_list = load_data_records(
        dataset_name=args.dataset_name,
        dataset_split=args.dataset_split,
        dataset_path=args.dataset_path,
    )
    prepared_prefix_map = load_prepared_progressive_prefixes(args.prepared_prefixes_path)
    with open(args.prepared_prefixes_path, "r", encoding="utf-8") as handle:
        prepared_payload = json.load(handle)
    prepared_num_steps = prepared_payload.get("num_progressive_steps")
    if prepared_num_steps != args.num_progressive_steps:
        raise ValueError(
            f"Prepared prefixes were built with num_progressive_steps={prepared_num_steps}, "
            f"but the run requested {args.num_progressive_steps}."
        )
    prepared_includes_zero_step = bool(
        prepared_payload.get("includes_zero_progressive_step", False)
    )

    llm = LLM(
        model=runtime["model_load_path"],
        tensor_parallel_size=runtime["tensor_parallel_size"],
        gpu_memory_utilization=runtime["gpu_memory_utilization"],
        enable_prefix_caching=args.enable_prefix_caching,
    )
    sampling_params = SamplingParams(n=args.num_samples, **runtime["sampling_kwargs"])
    max_model_len = infer_max_model_len(llm, tokenizer)
    max_input_tokens = None
    if max_model_len is not None:
        max_input_tokens = max_model_len - runtime["sampling_kwargs"].get("max_tokens", 0)
        if max_input_tokens <= 0:
            raise ValueError(
                f"Invalid token budget: max_model_len={max_model_len}, "
                f"generation_max_tokens={runtime['sampling_kwargs'].get('max_tokens', 0)}."
            )

    all_prompts = []
    all_meta = []
    selected_step_indices = None
    if args.step_indices:
        selected_step_indices = {
            int(item.strip()) for item in args.step_indices.split(",") if item.strip()
        }
    truncated_prompt_count = 0
    total_trimmed_reasoning_tokens = 0
    for index, sample in enumerate(dataset_list):
        problem_idx = sample.get("problem_idx", index)
        gold = str(sample["answer"])
        prepared_item = prepared_prefix_map.get(problem_idx)
        if prepared_item is None:
            if args.skip_missing_prepared_prefixes:
                continue
            raise KeyError(
                f"Missing prepared prefixes for problem_idx={problem_idx} in "
                f"{args.prepared_prefixes_path}."
            )
        progressive_solutions = prepared_item.get("progressive_solutions", [])
        full_solution_tokens = prepared_item.get("full_solution_tokens", 0)
        progressive_solution_tokens = prepared_item.get("progressive_solution_tokens", [])
        step_payload = build_progressive_step_payload(
            progressive_solutions=progressive_solutions,
            progressive_solution_tokens=progressive_solution_tokens,
            num_progressive_steps=args.num_progressive_steps,
            include_zero_step=args.include_zero_step,
            prepared_includes_zero_step=prepared_includes_zero_step,
        )

        base_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": build_aime_prompt(sample["problem"])}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )

        for step_idx, step_info in step_payload.items():
            if selected_step_indices is not None and step_idx not in selected_step_indices:
                continue
            partial_solution = step_info["partial_solution"]
            (
                model_input,
                used_partial_solution,
                input_tokens,
                trimmed_reasoning_tokens,
                was_truncated_to_fit,
            ) = build_progressive_answer_prompt_with_budget(
                tokenizer,
                base_prompt,
                partial_solution,
                model_name=runtime["model_name"],
                force_answer=args.force_answer,
                max_input_tokens=max_input_tokens,
            )
            if was_truncated_to_fit:
                truncated_prompt_count += 1
                total_trimmed_reasoning_tokens += trimmed_reasoning_tokens
            if args.force_answer:
                validate_thinking_prefill_input(
                    model_input,
                    "force_answer",
                    forced_answer_prefix=FORCED_ANSWER_PREFIX,
                )
            all_prompts.append(model_input)
            all_meta.append(
                {
                    "problem_idx": problem_idx,
                    "gold": gold,
                    "step_idx": step_idx,
                    "num_steps": args.num_progressive_steps,
                    "partial_sol_tokens": step_info["partial_solution_tokens"],
                    "full_sol_tokens": full_solution_tokens,
                    "used_partial_solution": used_partial_solution,
                    "input_tokens": input_tokens,
                    "trimmed_reasoning_tokens": trimmed_reasoning_tokens,
                    "was_truncated_to_fit": was_truncated_to_fit,
                }
            )

    if not all_prompts:
        raise ValueError(
            "No prompts were generated. Check --step-indices against the available progressive steps."
        )

    outputs = llm.generate(all_prompts, sampling_params=sampling_params)

    total = len({meta["problem_idx"] for meta in all_meta})
    sample_level_total = total * args.num_samples
    correct_by_step: dict[int, int] = {
        step_idx: 0
        for step_idx in sorted({meta["step_idx"] for meta in all_meta})
    }
    sample_level_correct_by_step: dict[int, int] = {
        step_idx: 0
        for step_idx in sorted({meta["step_idx"] for meta in all_meta})
    }
    results = []
    majority_vote_results = []

    rng = random.Random(SEED)

    for output_object, meta in zip(outputs, all_meta):
        sample_predictions = []
        for sample_idx, sampled_output in enumerate(output_object.outputs, start=1):
            continuation = sampled_output.text
            prediction = extract_forced_answer_continuation(continuation)
            is_correct = prediction == meta["gold"]
            if is_correct:
                sample_level_correct_by_step[meta["step_idx"]] += 1
            sample_predictions.append(prediction)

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
                    "full_sol_tokens": meta["full_sol_tokens"],
                    "used_partial_solution": meta["used_partial_solution"],
                    "input_tokens": meta["input_tokens"],
                    "trimmed_reasoning_tokens": meta["trimmed_reasoning_tokens"],
                    "was_truncated_to_fit": meta["was_truncated_to_fit"],
                    "input": output_object.prompt,
                    "output": continuation,
                }
            )

        valid_predictions = [prediction for prediction in sample_predictions if prediction not in (None, "")]
        prediction_counts = Counter(valid_predictions)
        vote_count = max(prediction_counts.values()) if prediction_counts else 0
        tied_predictions = [
            answer for answer, count in prediction_counts.items() if count == vote_count
        ]
        majority_prediction = rng.choice(tied_predictions) if tied_predictions else None
        is_tie = len(tied_predictions) > 1
        vote_is_correct = majority_prediction == meta["gold"]
        if vote_is_correct:
            correct_by_step[meta["step_idx"]] += 1
        majority_vote_results.append(
            {
                "problem_idx": meta["problem_idx"],
                "step_idx": meta["step_idx"],
                "num_steps": meta["num_steps"],
                "gold_answer": meta["gold"],
                "majority_predicted_answer": majority_prediction,
                "majority_vote_count": vote_count,
                "num_samples": args.num_samples,
                "is_tie": is_tie,
                "is_correct": vote_is_correct,
            }
        )

    accuracy_by_step = {
        step_idx: (count / total if total else 0.0)
        for step_idx, count in correct_by_step.items()
    }
    sample_level_accuracy_by_step = {
        step_idx: (count / sample_level_total if sample_level_total else 0.0)
        for step_idx, count in sample_level_correct_by_step.items()
    }
    timing = build_timing_metadata(start_time, time.time())
    print(f"\nAccuracy by step (majority vote over n={args.num_samples} samples):")
    for step_idx, accuracy in accuracy_by_step.items():
        print(
            f"  step {step_idx}/{args.num_progressive_steps}: "
            f"{correct_by_step[step_idx]}/{total} = {accuracy:.4f}"
        )
    if truncated_prompt_count:
        print(
            f"Prompts truncated to fit context: {truncated_prompt_count}/{len(all_meta)} "
            f"(trimmed_reasoning_tokens={total_trimmed_reasoning_tokens})"
        )
    print(f"Elapsed: {timing['elapsed_seconds']:.2f}s")

    source_model_label = args.source_model_label
    if source_model_label is None:
        source_model_label = prepared_payload.get("source_tokenizer_name", "source")

    output_path = args.output_path or build_default_output_path(
        model_name=runtime["model_name"],
        dataset_name=args.dataset_path or args.dataset_name,
        stem_suffix=(
            f"prefill_progressive{args.num_progressive_steps}_from_{source_model_label}"
            f"{'_force_answer' if args.force_answer else ''}"
        ).replace("__", "_").strip("_"),
    )
    dataset_metadata_name = get_dataset_metadata_name(
        args.dataset_name,
        args.dataset_path,
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "model_name": runtime["model_name"],
                "dataset_name": dataset_metadata_name,
                "dataset_split": args.dataset_split,
                "dataset_path": (
                    resolve_path_from_root(args.dataset_path)
                    if args.dataset_path
                    else None
                ),
                "prepared_prefixes_path": args.prepared_prefixes_path,
                "prepared_prefixes_source_results_path": prepared_payload.get("source_results_path"),
                "prepared_prefixes_source_field": prepared_payload.get("source_field"),
                "prepared_prefixes_source_format": prepared_payload.get("source_format"),
                "source_model_label": source_model_label,
                "num_progressive_steps": args.num_progressive_steps,
                "includes_zero_progressive_step": 0 in correct_by_step,
                "force_answer": args.force_answer,
                "num_samples": args.num_samples,
                "sample_idx_offset": args.sample_idx_offset,
                "decode_mode": args.decode_mode,
                "sampling_params": runtime["sampling_kwargs"],
                "aggregation": "majority_vote",
                "majority_vote_tie_breaker": f"random_seed_{SEED}",
                "timing": timing,
                "max_model_len": max_model_len,
                "max_input_tokens": max_input_tokens,
                "num_truncated_prompts": truncated_prompt_count,
                "total_trimmed_reasoning_tokens": total_trimmed_reasoning_tokens,
                "accuracy_by_step": {
                    f"step_{step_idx}": accuracy
                    for step_idx, accuracy in accuracy_by_step.items()
                },
                "num_correct_by_step": {
                    f"step_{step_idx}": count
                    for step_idx, count in correct_by_step.items()
                },
                "num_total": total,
                "sample_level_accuracy_by_step": {
                    f"step_{step_idx}": accuracy
                    for step_idx, accuracy in sample_level_accuracy_by_step.items()
                },
                "sample_level_num_correct_by_step": {
                    f"step_{step_idx}": count
                    for step_idx, count in sample_level_correct_by_step.items()
                },
                "sample_level_num_total": sample_level_total,
                "majority_vote_results": majority_vote_results,
                "results": results,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
