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
    resolve_sampling_settings,
    resolve_path_from_root,
)
from software.core.aime_vllm_gpt_oss_common import extract_text_after_gpt_oss_final_channel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AIME 2024-2026 full evaluation for GPT-OSS models with Harmony prompts."
    )
    parser.add_argument("--model-name", type=str, default="openai/gpt-oss-20b")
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
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        choices=["low", "medium", "high"],
        default="medium",
        help="Harmony reasoning effort level for GPT-OSS.",
    )
    parser.add_argument("--output-path", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from openai_harmony import (
        HarmonyEncodingName,
        Conversation,
        Message,
        ReasoningEffort,
        Role,
        SystemContent,
        load_harmony_encoding,
    )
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

    encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
    stop_token_ids = encoding.stop_tokens_for_assistant_actions()
    reasoning_effort_map = {
        "low": ReasoningEffort.LOW,
        "medium": ReasoningEffort.MEDIUM,
        "high": ReasoningEffort.HIGH,
    }
    system_message = SystemContent.new().with_reasoning_effort(
        reasoning_effort_map[args.reasoning_effort]
    )

    def build_prefill_ids(problem: str) -> list[int]:
        conversation = Conversation.from_messages(
            [
                Message.from_role_and_content(Role.SYSTEM, system_message),
                Message.from_role_and_content(Role.USER, build_aime_prompt(problem)),
            ]
        )
        return encoding.render_conversation_for_completion(conversation, Role.ASSISTANT)

    def build_input_text(problem: str) -> str:
        return encoding.decode_utf8(build_prefill_ids(problem))

    llm = LLM(
        model=runtime["model_load_path"],
        tensor_parallel_size=runtime["tensor_parallel_size"],
        gpu_memory_utilization=runtime["gpu_memory_utilization"],
    )
    sampling_params = SamplingParams(
        stop_token_ids=stop_token_ids,
        **runtime["sampling_kwargs"],
    )

    prompts = []
    batch_meta = []
    for index, sample in enumerate(dataset_list):
        problem = sample["problem"]
        prompts.append({"prompt_token_ids": build_prefill_ids(problem)})
        batch_meta.append(
            {
                "problem_idx": sample.get("problem_idx", index),
                "gold": str(sample["answer"]),
                "input": build_input_text(problem),
            }
        )

    perf_start = time.perf_counter()
    wall_start = time.time()
    outputs = llm.generate(prompts=prompts, sampling_params=sampling_params)
    elapsed_seconds = time.perf_counter() - perf_start

    results = []
    correct = 0
    extraction_failed = 0
    input_token_lengths: List[int] = []
    output_token_lengths: List[int] = []

    for output_object, meta in zip(outputs, batch_meta):
        generation = output_object.outputs[0]
        output_text = encoding.decode_utf8(generation.token_ids)
        final_message_text = extract_text_after_gpt_oss_final_channel(output_text)
        prediction = extract_last_boxed_answer(final_message_text)
        failed = prediction is None
        is_correct = prediction == meta["gold"]

        correct += int(is_correct)
        extraction_failed += int(failed)
        input_tokens = len(getattr(output_object, "prompt_token_ids", None) or [])
        output_tokens = len(getattr(generation, "token_ids", None) or [])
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
                "input": meta["input"],
                "output": output_text,
            }
        )

    total = len(dataset_list)
    accuracy = correct / total if total else 0.0
    timing = build_timing_metadata(wall_start, wall_start + elapsed_seconds)
    metrics = {
        "question_count": total,
        "extraction_failed": extraction_failed,
        "avg_input_tokens": sum(input_token_lengths) / max(total, 1),
        "max_input_tokens": max(input_token_lengths, default=0),
        "avg_output_tokens": sum(output_token_lengths) / max(total, 1),
        "max_output_tokens": max(output_token_lengths, default=0),
        "elapsed_seconds": elapsed_seconds,
        "questions_per_second": (total / elapsed_seconds if elapsed_seconds > 0 else 0.0),
    }

    print(f"\nModel: {runtime['model_name']}")
    print(f"Correct: {correct}/{total}")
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

    suffix = (
        f"full_io_text_only_{args.reasoning_effort}"
        f"{'_greedy' if args.decode_mode == 'greedy' else ''}"
    )
    output_path = args.output_path or build_default_output_path(
        model_name=runtime["model_name"],
        dataset_name=args.dataset_path or args.dataset_name,
        stem_suffix=suffix,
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
                "reasoning_effort": args.reasoning_effort,
                "sampling_params": runtime["sampling_kwargs"],
                "timing": timing,
                "accuracy": accuracy,
                "num_correct": correct,
                "num_total": total,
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
