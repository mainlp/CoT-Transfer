import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software.core.aime_vllm_common import (
    build_cumulative_prefixes_from_solution,
    build_default_output_path,
    build_timing_metadata,
    count_tokens,
    load_solution_map_from_results,
    resolve_source_tokenizer_name,
)
from software.core.aime_vllm_gpt_oss_common import load_gpt_oss_solution_map_from_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare reusable progressive reasoning prefixes using the source model tokenizer."
    )
    parser.add_argument("--source-results-path", type=str, required=True)
    parser.add_argument("--source-field", type=str, default="output")
    parser.add_argument(
        "--source-format",
        type=str,
        choices=["deepseek", "gpt-oss"],
        default="gpt-oss",
    )
    parser.add_argument("--source-tokenizer-name", type=str, default=None)
    parser.add_argument("--fallback-model-name", type=str, default=None)
    parser.add_argument("--source-model-label", type=str, default=None)
    parser.add_argument("--num-progressive-steps", type=int, default=10)
    parser.add_argument(
        "--include-zero-step",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--output-path", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_time = time.time()

    from transformers import AutoTokenizer

    source_tokenizer_name = resolve_source_tokenizer_name(
        source_tokenizer_name=args.source_tokenizer_name,
        source_results_path=args.source_results_path,
        fallback_model_name=args.fallback_model_name,
    )
    if not source_tokenizer_name:
        raise ValueError(
            "Unable to resolve source tokenizer name. Pass --source-tokenizer-name "
            "or --fallback-model-name explicitly."
        )

    if args.source_format == "gpt-oss":
        solution_map = load_gpt_oss_solution_map_from_results(
            path=args.source_results_path,
            source_field=args.source_field,
        )
    else:
        solution_map = load_solution_map_from_results(
            path=args.source_results_path,
            source_field=args.source_field,
        )

    tokenizer = AutoTokenizer.from_pretrained(source_tokenizer_name)

    prepared_prefixes = []
    for problem_idx in sorted(solution_map):
        full_solution = (solution_map.get(problem_idx, "") or "").strip()
        progressive_solutions = build_cumulative_prefixes_from_solution(
            tokenizer=tokenizer,
            solution_text=full_solution,
            num_parts=args.num_progressive_steps,
        )
        if args.include_zero_step:
            progressive_solutions = [""] + progressive_solutions
        prepared_prefixes.append(
            {
                "problem_idx": int(problem_idx),
                "full_solution": full_solution,
                "full_solution_tokens": count_tokens(tokenizer, full_solution),
                "progressive_solutions": progressive_solutions,
                "progressive_solution_tokens": [
                    count_tokens(tokenizer, partial_solution)
                    for partial_solution in progressive_solutions
                ],
            }
        )

    timing = build_timing_metadata(start_time, time.time())
    output_path = args.output_path or build_default_output_path(
        model_name=source_tokenizer_name,
        dataset_name="aime",
        stem_suffix=(
            f"prepared_progressive_prefixes{args.num_progressive_steps}_"
            f"{args.source_format}_{args.source_field}"
        ),
    )

    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "source_results_path": args.source_results_path,
                "source_field": args.source_field,
                "source_format": args.source_format,
                "source_tokenizer_name": source_tokenizer_name,
                "source_model_label": args.source_model_label,
                "num_progressive_steps": args.num_progressive_steps,
                "includes_zero_progressive_step": args.include_zero_step,
                "num_items": len(prepared_prefixes),
                "timing": timing,
                "prepared_prefixes": prepared_prefixes,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Prepared {len(prepared_prefixes)} items with tokenizer {source_tokenizer_name}")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
