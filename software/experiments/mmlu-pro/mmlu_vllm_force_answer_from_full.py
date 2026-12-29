import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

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
from software.core.mmlu_pro_common import extract_answer, extract_reasoning_prefix
from software.core.mmlu_pro_gpt_oss_common import (
    FORCE_ANSWER_PREFIX as GPT_OSS_FORCE_ANSWER_PREFIX,
    build_gpt_oss_mmlu_forced_suffix,
)


STANDARD_FORCE_ANSWER_PREFIX = "Based on the reasoning so far, the final answer is ("
RUN_MODE = "force_answer_from_full"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run force-answer decoding from existing MMLU-Pro full result files."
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

    candidate_sentences = list(sentences)
    removed_sentences = 0
    while candidate_sentences:
        candidate_sentences.pop()
        removed_sentences += 1
        candidate_reasoning = " ".join(candidate_sentences).strip()
        model_input = source_input + candidate_reasoning + prompt_suffix
        if count_tokens(tokenizer, model_input) <= max_input_tokens:
            return model_input, candidate_reasoning, True, removed_sentences

    return fixed_prompt, "", True, removed_sentences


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

    candidate_sentences = list(sentences)
    removed_sentences = 0
    while candidate_sentences:
        candidate_sentences.pop()
        removed_sentences += 1
        candidate_reasoning = " ".join(candidate_sentences).strip()
        model_input = source_input + build_gpt_oss_mmlu_forced_suffix(candidate_reasoning)
        if count_tokens(tokenizer, model_input) <= max_input_tokens:
            return model_input, candidate_reasoning, True, removed_sentences

    return fixed_prompt, "", True, removed_sentences


def build_default_output_path(source_results_path: str) -> str:
    source_path = Path(source_results_path)
    stem = source_path.stem
    if stem.endswith("_results"):
        stem = stem[: -len("_results")]
    if stem.endswith("_full"):
        stem = stem[: -len("_full")]
    return str(
        source_path.with_name(f"{stem}_force_answer_from_full.json")
    )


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
            }
        )

    outputs = llm.generate(prompts, sampling_params=sampling_params)

    records = []
    correct = 0
    for output_object, item_meta in zip(outputs, metadata):
        for sample_pos, sample_output in enumerate(output_object.outputs):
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

    total = len(records)
    accuracy = correct / total if total else 0.0
    elapsed_seconds = time.time() - start_time

    output_path = args.output_path or build_default_output_path(args.source_results_path)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "model_name": runtime["model_name"],
                "run_mode": RUN_MODE,
                "source_results_path": args.source_results_path,
                "source_layout": source_layout,
                "decode_mode": args.decode_mode,
                "sampling_params": sampling_kwargs,
                "num_samples": args.num_samples,
                "sample_idx_offset": args.sample_idx_offset,
                "max_model_len": max_model_len,
                "max_input_tokens": max_input_tokens,
                "accuracy": accuracy,
                "num_correct": correct,
                "num_total": total,
                "elapsed_seconds": elapsed_seconds,
                "num_truncated_prompts": truncated_prompt_count,
                "results": records,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Correct: {correct}/{total}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Elapsed: {elapsed_seconds:.2f}s")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
