import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software.core.aime_vllm_common import (
    build_cumulative_prefixes_from_solution,
    build_timing_metadata,
    count_tokens,
    extract_reasoning_prefix,
    resolve_reasoning_source_format,
    resolve_source_tokenizer_name,
)
from software.core.aime_vllm_gpt_oss_common import extract_gpt_oss_analysis_prefix
from software.core.zebralogic_common import resolve_selected_sizes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare reusable progressive reasoning prefixes from Zebralogic full-run outputs."
    )
    parser.add_argument("--source-results-path", type=str, required=True)
    parser.add_argument("--source-field", type=str, default="model_output")
    parser.add_argument(
        "--source-format",
        type=str,
        choices=["auto", "deepseek", "gpt-oss"],
        default="auto",
    )
    parser.add_argument("--source-tokenizer-name", type=str, default=None)
    parser.add_argument("--fallback-model-name", type=str, default=None)
    parser.add_argument("--source-model-label", type=str, default=None)
    parser.add_argument("--selected-sizes", type=str, default="all")
    parser.add_argument("--num-progressive-steps", type=int, default=10)
    parser.add_argument("--output-path", type=str, default=None)
    return parser.parse_args()


def build_selected_sizes_tag(selected_sizes: str) -> str:
    if not selected_sizes or selected_sizes.strip() == "all":
        return "all"
    tokens = [each.strip().lower() for each in selected_sizes.split(",") if each.strip()]
    normalized = [token.replace("*", "x") for token in tokens]
    return "_".join(normalized)


def build_output_path(source_results_path: str, num_steps: int, selected_sizes: str) -> str:
    source_path = Path(source_results_path)
    source_stem = source_path.stem
    suffix = "_vllm_zebralogic_eval_results"
    if source_stem.endswith(suffix):
        source_stem = source_stem[: -len(suffix)]
    size_tag = build_selected_sizes_tag(selected_sizes)
    if size_tag == "all":
        output_name = f"{source_stem}_prepared_progressive_prefixes{num_steps}_output.json"
    else:
        output_name = (
            f"{source_stem}_prepared_progressive_prefixes{num_steps}"
            f"_selected_sizes_{size_tag}_output.json"
        )
    return str(source_path.with_name(output_name))


def extract_source_text(item: Dict, source_field: str) -> str:
    source_text = item.get(source_field)
    if source_text is None and source_field == "output":
        source_text = item.get("model_output")
    if source_text is None:
        source_text = item.get("model_output")
    return source_text or ""


def main() -> None:
    args = parse_args()
    if args.num_progressive_steps <= 0:
        raise ValueError("--num-progressive-steps must be a positive integer.")

    start_time = time.time()

    with open(args.source_results_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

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

    source_model_label = args.source_model_label or source_tokenizer_name.split("/")[-1]
    source_format = resolve_reasoning_source_format(
        requested_source_format=args.source_format,
        source_model_label=source_model_label,
        source_results_path=args.source_results_path,
    )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source_tokenizer_name)

    records = payload.get("records", [])
    selected_sizes, selected_records = resolve_selected_sizes(records, args.selected_sizes)
    prepared_prefixes = []
    for item in selected_records:
        puzzle_id = item.get("id")
        if puzzle_id is None:
            continue

        source_text = extract_source_text(item, args.source_field)
        if source_format == "gpt-oss":
            full_solution, _ = extract_gpt_oss_analysis_prefix(source_text)
        else:
            full_solution, _ = extract_reasoning_prefix(source_text)

        full_solution = (full_solution or "").strip()
        progressive_solutions = build_cumulative_prefixes_from_solution(
            tokenizer=tokenizer,
            solution_text=full_solution,
            num_parts=args.num_progressive_steps,
        )
        prepared_prefixes.append(
            {
                "puzzle_id": str(puzzle_id),
                "size": item.get("size"),
                "full_solution": full_solution,
                "full_solution_tokens": count_tokens(tokenizer, full_solution),
                "progressive_solutions": progressive_solutions,
                "progressive_solution_tokens": [
                    count_tokens(tokenizer, partial_solution)
                    for partial_solution in progressive_solutions
                ],
            }
        )

    output_path = args.output_path or build_output_path(
        args.source_results_path,
        args.num_progressive_steps,
        args.selected_sizes,
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "source_results_path": args.source_results_path,
                "source_field": args.source_field,
                "source_format": source_format,
                "source_tokenizer_name": source_tokenizer_name,
                "source_model_label": source_model_label,
                "selected_sizes": selected_sizes,
                "num_progressive_steps": args.num_progressive_steps,
                "num_items": len(prepared_prefixes),
                "timing": build_timing_metadata(start_time, time.time()),
                "prepared_prefixes": prepared_prefixes,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"Prepared {len(prepared_prefixes)} Zebralogic prefixes with tokenizer "
        f"{source_tokenizer_name}"
    )
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
