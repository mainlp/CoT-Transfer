import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software.core.aime_vllm_common import (
    DEFAULT_DATASET_NAME,
    DEFAULT_DATASET_SPLIT,
    build_aime_prompt,
    build_default_output_path,
    build_timing_metadata,
    extract_last_boxed_answer,
    get_data_path,
    get_default_config_path,
    get_dataset_metadata_name,
    load_data_records,
    resolve_path_from_root,
    resolve_sampling_settings,
    strip_text_after_thinking,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AIME 2024-2026 full evaluation with vLLM."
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
        help="Use sampling from config or force greedy decoding.",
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
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument("--output-path", type=str, default=None)
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Disable enable_thinking in the chat template.",
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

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

    dataset_list = load_data_records(
        dataset_name=args.dataset_name,
        dataset_split=args.dataset_split,
        dataset_path=args.dataset_path,
    )

    llm = LLM(
        model=runtime["model_load_path"],
        tensor_parallel_size=runtime["tensor_parallel_size"],
        gpu_memory_utilization=runtime["gpu_memory_utilization"],
        enable_prefix_caching=args.enable_prefix_caching,
    )
    sampling_params = SamplingParams(**runtime["sampling_kwargs"])

    batch_messages = []
    batch_meta = []
    for index, sample in enumerate(dataset_list):
        batch_messages.append(
            [{"role": "user", "content": build_aime_prompt(sample["problem"])}]
        )
        batch_meta.append(
            {
                "problem_idx": sample.get("problem_idx", index),
                "gold": str(sample["answer"]),
            }
        )

    perf_start = time.perf_counter()
    wall_start = time.time()
    outputs = llm.chat(
        batch_messages,
        sampling_params=sampling_params,
        chat_template_kwargs={"enable_thinking": not args.disable_thinking},
    )
    elapsed_seconds = time.perf_counter() - perf_start

    results = []
    correct = 0
    extraction_failed = 0
    input_token_lengths: List[int] = []
    output_token_lengths: List[int] = []

    for output_object, meta in zip(outputs, batch_meta):
        output = output_object.outputs[0]
        raw_text = output.text
        model_input = output_object.prompt
        prompt_token_ids = getattr(output_object, "prompt_token_ids", None) or []
        output_token_ids = getattr(output, "token_ids", None) or []
        input_tokens = len(prompt_token_ids)
        output_tokens = len(output_token_ids)

        answer_text = strip_text_after_thinking(raw_text)
        prediction = extract_last_boxed_answer(answer_text)
        failed = prediction is None
        is_correct = prediction == meta["gold"]

        correct += int(is_correct)
        extraction_failed += int(failed)
        input_token_lengths.append(input_tokens)
        output_token_lengths.append(output_tokens)

        results.append(
            {
                "problem_idx": meta["problem_idx"],
                "gold": meta["gold"],
                "pred": prediction,
                "correct": is_correct,
                "extraction_failed": failed,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "input": model_input,
                "output": raw_text,
            }
        )

    question_count = len(dataset_list)
    accuracy = correct / question_count if question_count else 0.0
    timing = build_timing_metadata(wall_start, wall_start + elapsed_seconds)
    metrics = {
        "question_count": question_count,
        "extraction_failed": extraction_failed,
        "avg_input_tokens": sum(input_token_lengths) / max(question_count, 1),
        "max_input_tokens": max(input_token_lengths, default=0),
        "avg_output_tokens": sum(output_token_lengths) / max(question_count, 1),
        "max_output_tokens": max(output_token_lengths, default=0),
        "elapsed_seconds": elapsed_seconds,
        "questions_per_second": (
            question_count / elapsed_seconds if elapsed_seconds > 0 else 0.0
        ),
    }

    print(f"\nCorrect: {correct}/{question_count}")
    print(f"Accuracy: {accuracy:.4f}")
    print(
        f"extraction_failed={metrics['extraction_failed']}, "
        f"avg_input_tokens={metrics['avg_input_tokens']:.1f}, "
        f"max_input_tokens={metrics['max_input_tokens']}, "
        f"avg_output_tokens={metrics['avg_output_tokens']:.1f}, "
        f"max_output_tokens={metrics['max_output_tokens']}, "
        f"time={metrics['elapsed_seconds']:.2f}s, "
        f"qps={metrics['questions_per_second']:.2f}"
    )

    output_path = args.output_path or build_default_output_path(
        model_name=runtime["model_name"],
        dataset_name=args.dataset_path or args.dataset_name,
        stem_suffix="full",
    )
    dataset_metadata_name = get_dataset_metadata_name(
        args.dataset_name,
        args.dataset_path,
    )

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
                "decode_mode": args.decode_mode,
                "sampling_params": runtime["sampling_kwargs"],
                "timing": timing,
                "accuracy": accuracy,
                "num_correct": correct,
                "num_total": question_count,
                "metrics": metrics,
                "results": results,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
