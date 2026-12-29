import argparse
from collections import Counter
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, List

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software.core.aime_vllm_common import (
    build_timing_metadata,
    build_model_thinking_prefill,
    count_tokens,
    extract_forced_answer_continuation,
    get_default_config_path,
    resolve_sampling_settings,
    split_text_into_sentences,
    validate_thinking_prefill_input,
)
from software.core.aime_vllm_gpt_oss_common import (
    GPT_OSS_FORCED_ANSWER_PREFIX,
    build_gpt_oss_forced_suffix,
    extract_gpt_oss_forced_answer,
    validate_gpt_oss_reasoning_input,
)


RUN_MODE = "force_answer_from_continue"
SEED = 20260429


def strip_reasoning_after_first_think_close(text: str) -> str:
    if not text:
        return ""
    marker = "</think>"
    idx = text.find(marker)
    if idx == -1:
        return text.strip()
    return text[:idx].strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run force-answer decoding from existing AIME progressive-continue results."
        )
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help=(
            "Target model name. If omitted, infer from source results payload model_name."
        ),
    )
    parser.add_argument(
        "--config",
        type=str,
        default=get_default_config_path(),
        help="Path to model sampling config JSON.",
    )
    parser.add_argument(
        "--decode-mode",
        type=str,
        choices=["config", "greedy"],
        default="config",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument(
        "--force-answer-max-tokens",
        type=int,
        default=8,
        help="Max generation tokens for force-answer decoding.",
    )
    parser.add_argument(
        "--source-results-path",
        type=str,
        required=True,
        help="Path to an AIME continue results JSON file.",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        choices=["low", "medium", "high"],
        default="low",
        help="Used only when target model is GPT-OSS.",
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
        help="Added to each emitted sample_idx (useful for chunked sampling runs).",
    )
    parser.add_argument(
        "--preserve-source-sample-idx",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "When the source continue file already contains sampled records, preserve "
            "each source record's sample_idx. Requires --num-samples 1."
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


def load_source_payload(path: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("results") or []
    if not isinstance(records, list) or not records:
        raise ValueError(f"Source results have no records: {path}")
    return payload, records


def resolve_target_model_name(args: argparse.Namespace, payload: dict[str, Any]) -> str:
    if args.model_name:
        return args.model_name
    model_name = payload.get("model_name")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(
            "--model-name is required when source payload has no valid model_name."
        )
    return model_name


def build_default_output_path(source_results_path: str) -> str:
    source_path = Path(source_results_path)
    stem = source_path.stem
    if stem.endswith("_continue"):
        stem = stem[: -len("_continue")]
    if stem.endswith("_force_answer_from_continue"):
        stem = stem[: -len("_force_answer_from_continue")]
    if stem.endswith("_continue_then_force_answer"):
        stem = stem[: -len("_continue_then_force_answer")]
    return str(source_path.with_name(f"{stem}_force_answer_from_continue.json"))


def build_regular_force_answer_prompt_with_budget(
    tokenizer: object,
    continue_prompt: str,
    continued_reasoning: str,
    *,
    model_name: str,
    max_input_tokens: int | None,
) -> tuple[str, str, int, int, bool]:
    if max_input_tokens is None:
        prompt = continue_prompt + build_model_thinking_prefill(
            model_name=model_name,
            partial_reasoning=continued_reasoning,
            close_thinking=True,
            force_answer=True,
        )
        validate_thinking_prefill_input(prompt, "force_answer")
        return prompt, continued_reasoning, count_tokens(tokenizer, prompt), 0, False

    prompt_suffix = build_model_thinking_prefill(
        model_name=model_name,
        partial_reasoning="",
        close_thinking=True,
        force_answer=True,
    )
    fixed_prompt = continue_prompt + prompt_suffix
    fixed_tokens = count_tokens(tokenizer, fixed_prompt)
    if fixed_tokens > max_input_tokens:
        raise ValueError(
            "Prompt scaffold exceeds token budget: "
            f"fixed_tokens={fixed_tokens}, max_input_tokens={max_input_tokens}."
        )

    prompt = continue_prompt + build_model_thinking_prefill(
        model_name=model_name,
        partial_reasoning=continued_reasoning,
        close_thinking=True,
        force_answer=True,
    )
    validate_thinking_prefill_input(prompt, "force_answer")
    prompt_tokens = count_tokens(tokenizer, prompt)
    if prompt_tokens <= max_input_tokens:
        return prompt, continued_reasoning, prompt_tokens, 0, False

    sentences = split_text_into_sentences(tokenizer, continued_reasoning)
    if not sentences:
        validate_thinking_prefill_input(fixed_prompt, "force_answer")
        return fixed_prompt, "", fixed_tokens, 0, True

    candidate = list(sentences)
    original_reasoning_tokens = count_tokens(tokenizer, continued_reasoning)
    while candidate:
        candidate.pop()
        candidate_reasoning = " ".join(candidate).strip()
        prompt = continue_prompt + build_model_thinking_prefill(
            model_name=model_name,
            partial_reasoning=candidate_reasoning,
            close_thinking=True,
            force_answer=True,
        )
        validate_thinking_prefill_input(prompt, "force_answer")
        prompt_tokens = count_tokens(tokenizer, prompt)
        if prompt_tokens <= max_input_tokens:
            trimmed_tokens = (
                original_reasoning_tokens - count_tokens(tokenizer, candidate_reasoning)
            )
            return prompt, candidate_reasoning, prompt_tokens, trimmed_tokens, True

    validate_thinking_prefill_input(fixed_prompt, "force_answer")
    return fixed_prompt, "", fixed_tokens, original_reasoning_tokens, True


def build_gpt_oss_force_answer_prompt_with_budget(
    tokenizer: object,
    continue_prompt: str,
    continued_reasoning: str,
    *,
    max_input_tokens: int | None,
) -> tuple[str, str, int, int, bool]:
    def build_prompt(partial_analysis: str) -> str:
        prompt = continue_prompt + build_gpt_oss_forced_suffix(
            partial_analysis=partial_analysis,
            force_analysis=True,
            force_answer=True,
        )
        validate_gpt_oss_reasoning_input(
            prompt,
            "force_answer",
            require_forced_answer_prefix=GPT_OSS_FORCED_ANSWER_PREFIX,
        )
        return prompt

    fixed_prompt = build_prompt("")
    fixed_tokens = count_tokens(tokenizer, fixed_prompt)
    if max_input_tokens is not None and fixed_tokens > max_input_tokens:
        raise ValueError(
            "Prompt scaffold exceeds token budget: "
            f"fixed_tokens={fixed_tokens}, max_input_tokens={max_input_tokens}."
        )

    prompt = build_prompt(continued_reasoning)
    prompt_tokens = count_tokens(tokenizer, prompt)
    if max_input_tokens is None or prompt_tokens <= max_input_tokens:
        return prompt, continued_reasoning, prompt_tokens, 0, False

    sentences = split_text_into_sentences(tokenizer, continued_reasoning)
    if not sentences:
        return fixed_prompt, "", fixed_tokens, 0, True

    candidate = list(sentences)
    original_reasoning_tokens = count_tokens(tokenizer, continued_reasoning)
    while candidate:
        candidate.pop()
        candidate_reasoning = " ".join(candidate).strip()
        prompt = build_prompt(candidate_reasoning)
        prompt_tokens = count_tokens(tokenizer, prompt)
        if prompt_tokens <= max_input_tokens:
            trimmed_tokens = (
                original_reasoning_tokens - count_tokens(tokenizer, candidate_reasoning)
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
    if args.preserve_source_sample_idx and args.num_samples != 1:
        raise ValueError("--preserve-source-sample-idx requires --num-samples 1.")

    source_payload, source_records = load_source_payload(args.source_results_path)
    target_model_name = resolve_target_model_name(args, source_payload)
    is_target_gpt_oss = "gpt-oss" in target_model_name.lower()

    runtime = resolve_sampling_settings(
        config_path=args.config,
        model_name=target_model_name,
        decode_mode=args.decode_mode,
        max_tokens=args.force_answer_max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
    )

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(runtime["model_load_path"])
    llm = LLM(
        model=runtime["model_load_path"],
        tensor_parallel_size=runtime["tensor_parallel_size"],
        gpu_memory_utilization=runtime["gpu_memory_utilization"],
        enable_prefix_caching=args.enable_prefix_caching,
    )

    sampling_params_kwargs = dict(runtime["sampling_kwargs"])
    if is_target_gpt_oss:
        from openai_harmony import HarmonyEncodingName, ReasoningEffort, load_harmony_encoding

        encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
        sampling_params_kwargs["stop_token_ids"] = (
            encoding.stop_tokens_for_assistant_actions()
        )
        reasoning_effort_map = {
            "low": ReasoningEffort.LOW,
            "medium": ReasoningEffort.MEDIUM,
            "high": ReasoningEffort.HIGH,
        }
        _ = reasoning_effort_map[args.reasoning_effort]
    sampling_params = SamplingParams(n=args.num_samples, **sampling_params_kwargs)

    max_model_len = infer_max_model_len(llm, tokenizer)
    max_input_tokens = None
    if max_model_len is not None:
        max_input_tokens = max(
            max_model_len - runtime["sampling_kwargs"].get("max_tokens", 0),
            0,
        )
        if max_input_tokens <= 0:
            raise ValueError(
                "Invalid token budget: "
                f"max_model_len={max_model_len}, "
                f"generation_max_tokens={runtime['sampling_kwargs'].get('max_tokens', 0)}."
            )

    prompt_payloads: list[Any] = []
    prompt_meta: list[dict[str, Any]] = []
    seen_step_indices: set[int] = set()

    wall_start = time.time()
    perf_start = time.perf_counter()

    for index, item in enumerate(source_records):
        continue_prompt = item.get("continue_input") or item.get("input")
        if not isinstance(continue_prompt, str):
            raise ValueError(
                "Each source result item must contain continue_input or input."
            )

        continued_reasoning = (
            item.get("continued_reasoning")
            or item.get("continue_output")
            or item.get("output")
            or ""
        )
        continued_reasoning = strip_reasoning_after_first_think_close(
            str(continued_reasoning)
        )

        problem_idx = int(item.get("problem_idx", index))
        step_idx = int(item.get("step_idx", -1))
        seen_step_indices.add(step_idx)
        gold = str(item.get("gold_answer") or item.get("gold") or "")
        source_sample_idx = item.get("sample_idx")
        if args.preserve_source_sample_idx:
            if not isinstance(source_sample_idx, int):
                raise ValueError(
                    "Source item is missing integer sample_idx while "
                    "--preserve-source-sample-idx is enabled."
                )
        elif not isinstance(source_sample_idx, int):
            source_sample_idx = None

        if is_target_gpt_oss:
            (
                force_prompt,
                used_reasoning,
                force_input_tokens,
                trimmed_reasoning_tokens,
                was_truncated,
            ) = build_gpt_oss_force_answer_prompt_with_budget(
                tokenizer,
                continue_prompt,
                continued_reasoning,
                max_input_tokens=max_input_tokens,
            )
            prompt_payloads.append({"prompt": force_prompt})
        else:
            (
                force_prompt,
                used_reasoning,
                force_input_tokens,
                trimmed_reasoning_tokens,
                was_truncated,
            ) = build_regular_force_answer_prompt_with_budget(
                tokenizer,
                continue_prompt,
                continued_reasoning,
                model_name=runtime["model_name"],
                max_input_tokens=max_input_tokens,
            )
            prompt_payloads.append(force_prompt)

        prompt_meta.append(
            {
                "problem_idx": problem_idx,
                "step_idx": step_idx,
                "num_steps": int(item.get("num_steps", source_payload.get("num_progressive_steps", 0))),
                "source_sample_idx": source_sample_idx,
                "gold": gold,
                "continue_predicted_answer": item.get("predicted_answer"),
                "source_reasoning": continued_reasoning,
                "used_reasoning": used_reasoning,
                "trimmed_reasoning_tokens": trimmed_reasoning_tokens,
                "was_truncated_to_fit": was_truncated,
                "force_answer_input_tokens": force_input_tokens,
            }
        )

    outputs = llm.generate(prompt_payloads, sampling_params=sampling_params)

    results = []
    majority_vote_results = []
    correct = 0
    sample_level_correct = 0
    extraction_failed = 0
    majority_extraction_failed = 0
    input_token_lengths: List[int] = []
    output_token_lengths: List[int] = []
    correct_by_step: dict[int, int] = {step: 0 for step in sorted(seen_step_indices)}
    total_by_step: dict[int, int] = {step: 0 for step in sorted(seen_step_indices)}
    sample_level_correct_by_step: dict[int, int] = {
        step: 0 for step in sorted(seen_step_indices)
    }
    sample_level_total_by_step: dict[int, int] = {
        step: 0 for step in sorted(seen_step_indices)
    }

    rng = random.Random(SEED)

    for output_object, meta in zip(outputs, prompt_meta):
        sample_predictions: list[Any] = []
        step_idx = int(meta["step_idx"])
        for sample_idx, sampled_output in enumerate(output_object.outputs, start=1):
            emitted_sample_idx = (
                int(meta["source_sample_idx"])
                if args.preserve_source_sample_idx
                else sample_idx + args.sample_idx_offset
            )
            continuation = sampled_output.text
            if is_target_gpt_oss:
                prediction = extract_gpt_oss_forced_answer(continuation)
            else:
                prediction = extract_forced_answer_continuation(continuation)
            failed = prediction is None
            is_correct = prediction == meta["gold"]

            sample_level_total_by_step[step_idx] = sample_level_total_by_step.get(step_idx, 0) + 1
            if is_correct:
                sample_level_correct_by_step[step_idx] = (
                    sample_level_correct_by_step.get(step_idx, 0) + 1
                )

            sample_level_correct += int(is_correct)
            extraction_failed += int(failed)
            sample_predictions.append(prediction)
            input_token_lengths.append(meta["force_answer_input_tokens"])
            output_token_lengths.append(count_tokens(tokenizer, continuation))

            results.append(
                {
                    "run_mode": RUN_MODE,
                    "problem_idx": meta["problem_idx"],
                    "step_idx": step_idx,
                    "sample_idx": emitted_sample_idx,
                    "source_sample_idx": meta["source_sample_idx"],
                    "num_steps": meta["num_steps"],
                    "gold_answer": meta["gold"],
                    "continue_predicted_answer": meta["continue_predicted_answer"],
                    "predicted_answer": prediction,
                    "is_correct": is_correct,
                    "extraction_failed": failed,
                    "source_reasoning": meta["source_reasoning"],
                    "used_reasoning": meta["used_reasoning"],
                    "trimmed_reasoning_tokens": meta["trimmed_reasoning_tokens"],
                    "was_truncated_to_fit": meta["was_truncated_to_fit"],
                    "force_answer_input_tokens": meta["force_answer_input_tokens"],
                    "force_answer_input": output_object.prompt,
                    "force_answer_output": continuation,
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
        vote_failed = majority_prediction is None
        vote_is_correct = majority_prediction == meta["gold"]
        is_tie = len(tied_predictions) > 1

        total_by_step[step_idx] = total_by_step.get(step_idx, 0) + 1
        if vote_is_correct:
            correct_by_step[step_idx] = correct_by_step.get(step_idx, 0) + 1

        correct += int(vote_is_correct)
        majority_extraction_failed += int(vote_failed)
        majority_vote_results.append(
            {
                "problem_idx": meta["problem_idx"],
                "step_idx": step_idx,
                "num_steps": meta["num_steps"],
                "gold_answer": meta["gold"],
                "majority_predicted_answer": majority_prediction,
                "majority_is_correct": vote_is_correct,
                "majority_extraction_failed": vote_failed,
                "majority_vote_count": vote_count,
                "num_samples": args.num_samples,
                "is_tie": is_tie,
            }
        )

    perf_end = time.perf_counter()
    elapsed_seconds = perf_end - perf_start
    total = len(prompt_meta)
    sample_level_total = len(prompt_meta) * args.num_samples
    accuracy = correct / total if total else 0.0
    sample_level_accuracy = (
        sample_level_correct / sample_level_total if sample_level_total else 0.0
    )
    timing = build_timing_metadata(wall_start, time.time())
    accuracy_by_step = {
        f"step_{step_idx}": (
            correct_by_step.get(step_idx, 0) / total_by_step.get(step_idx, 1)
            if total_by_step.get(step_idx, 0) > 0
            else 0.0
        )
        for step_idx in sorted(total_by_step)
    }
    num_correct_by_step = {
        f"step_{step_idx}": correct_by_step.get(step_idx, 0)
        for step_idx in sorted(total_by_step)
    }
    num_total_by_step = {
        f"step_{step_idx}": total_by_step.get(step_idx, 0)
        for step_idx in sorted(total_by_step)
    }
    sample_level_accuracy_by_step = {
        f"step_{step_idx}": (
            sample_level_correct_by_step.get(step_idx, 0)
            / sample_level_total_by_step.get(step_idx, 1)
            if sample_level_total_by_step.get(step_idx, 0) > 0
            else 0.0
        )
        for step_idx in sorted(sample_level_total_by_step)
    }
    sample_level_num_correct_by_step = {
        f"step_{step_idx}": sample_level_correct_by_step.get(step_idx, 0)
        for step_idx in sorted(sample_level_total_by_step)
    }
    sample_level_num_total_by_step = {
        f"step_{step_idx}": sample_level_total_by_step.get(step_idx, 0)
        for step_idx in sorted(sample_level_total_by_step)
    }
    metrics = {
        "record_count": total,
        "sample_level_record_count": sample_level_total,
        "extraction_failed": extraction_failed,
        "majority_extraction_failed": majority_extraction_failed,
        "avg_input_tokens": sum(input_token_lengths) / max(sample_level_total, 1),
        "max_input_tokens": max(input_token_lengths, default=0),
        "avg_output_tokens": sum(output_token_lengths) / max(sample_level_total, 1),
        "max_output_tokens": max(output_token_lengths, default=0),
        "elapsed_seconds": elapsed_seconds,
        "records_per_second": (
            sample_level_total / elapsed_seconds if elapsed_seconds > 0 else 0.0
        ),
    }

    print(f"\nCorrect (majority vote): {correct}/{total}")
    print(f"Accuracy: {accuracy:.4f}")
    print(
        f"Sample-level accuracy: {sample_level_correct}/{sample_level_total} = "
        f"{sample_level_accuracy:.4f}"
    )
    print(
        f"extraction_failed={metrics['extraction_failed']}, "
        f"majority_extraction_failed={metrics['majority_extraction_failed']}, "
        f"avg_input_tokens={metrics['avg_input_tokens']:.1f}, "
        f"max_input_tokens={metrics['max_input_tokens']}, "
        f"avg_output_tokens={metrics['avg_output_tokens']:.1f}, "
        f"max_output_tokens={metrics['max_output_tokens']}, "
        f"time={metrics['elapsed_seconds']:.2f}s, "
        f"rps={metrics['records_per_second']:.2f}"
    )

    output_path = args.output_path or build_default_output_path(args.source_results_path)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "model_name": runtime["model_name"],
                "decode_mode": args.decode_mode,
                "run_mode": RUN_MODE,
                "source_results_path": args.source_results_path,
                "source_model_name": source_payload.get("model_name"),
                "source_model_label": source_payload.get("source_model_label"),
                "dataset_name": source_payload.get("dataset_name"),
                "dataset_split": source_payload.get("dataset_split"),
                "dataset_path": source_payload.get("dataset_path"),
                "num_progressive_steps": source_payload.get("num_progressive_steps"),
                "includes_zero_progressive_step": source_payload.get(
                    "includes_zero_progressive_step"
                ),
                "force_answer_max_tokens": args.force_answer_max_tokens,
                "num_samples": args.num_samples,
                "sample_idx_offset": args.sample_idx_offset,
                "preserve_source_sample_idx": args.preserve_source_sample_idx,
                "source_sample_indices": sorted(
                    {
                        int(meta["source_sample_idx"])
                        for meta in prompt_meta
                        if isinstance(meta.get("source_sample_idx"), int)
                    }
                ),
                "sampling_params": runtime["sampling_kwargs"],
                "reasoning_effort": (args.reasoning_effort if is_target_gpt_oss else None),
                "aggregation": "majority_vote",
                "majority_vote_tie_breaker": f"random_seed_{SEED}",
                "timing": timing,
                "accuracy": accuracy,
                "num_correct": correct,
                "num_total": total,
                "accuracy_by_step": accuracy_by_step,
                "num_correct_by_step": num_correct_by_step,
                "num_total_by_step": num_total_by_step,
                "sample_level_accuracy": sample_level_accuracy,
                "sample_level_num_correct": sample_level_correct,
                "sample_level_num_total": sample_level_total,
                "sample_level_accuracy_by_step": sample_level_accuracy_by_step,
                "sample_level_num_correct_by_step": sample_level_num_correct_by_step,
                "sample_level_num_total_by_step": sample_level_num_total_by_step,
                "metrics": metrics,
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
