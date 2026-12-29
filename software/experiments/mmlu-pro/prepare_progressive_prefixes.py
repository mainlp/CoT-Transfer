import argparse
import json
import sys
from pathlib import Path

import transformers

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software.core.aime_vllm_common import (
    build_cumulative_prefixes_from_solution,
    count_tokens,
)
from software.core.mmlu_pro_common import extract_reasoning_prefix_by_format, find_source_text


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare reusable progressive prefixes from MMLU result files."
    )
    parser.add_argument("--source-results-path", type=str, required=True)
    parser.add_argument("--source-tokenizer-name", type=str, required=True)
    parser.add_argument("--source-model-label", type=str, default=None)
    parser.add_argument("--source-field", type=str, default="model_output")
    parser.add_argument(
        "--source-format",
        type=str,
        choices=["deepseek", "gpt-oss"],
        default="deepseek",
    )
    parser.add_argument("--num-progressive-steps", type=int, default=10)
    parser.add_argument("--output-path", type=str, default=None)
    return parser.parse_args()

def main():
    args = parse_args()

    with open(args.source_results_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    records = payload.get("records") or payload.get("results") or []
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.source_tokenizer_name)

    prepared_prefixes = []
    for item in records:
        question_id = item.get("question_id")
        if question_id is None:
            continue

        source_text, _ = find_source_text(item, args.source_field)
        full_solution, _ = extract_reasoning_prefix_by_format(
            source_text or "", args.source_format
        )
        progressive_solutions = build_cumulative_prefixes_from_solution(
            tokenizer=tokenizer,
            solution_text=full_solution,
            num_parts=args.num_progressive_steps,
        )
        prepared_prefixes.append(
            {
                "question_id": int(question_id),
                "category": item.get("category"),
                "full_solution": full_solution,
                "full_solution_tokens": count_tokens(tokenizer, full_solution),
                "progressive_solutions": progressive_solutions,
                "progressive_solution_tokens": [
                    count_tokens(tokenizer, partial_solution)
                    for partial_solution in progressive_solutions
                ],
            }
        )

    source_model_label = args.source_model_label or args.source_tokenizer_name.split("/")[-1]
    output_path = args.output_path
    if output_path is None:
        source_path = Path(args.source_results_path)
        source_stem = source_path.stem
        if source_stem.endswith("_full"):
            source_stem = source_stem[: -len("_full")]
        output_path = str(
            source_path.with_name(
                source_stem + f"_prepared_progressive_prefixes{args.num_progressive_steps}.json"
            )
        )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "source_results_path": args.source_results_path,
                "source_tokenizer_name": args.source_tokenizer_name,
                "source_model_label": source_model_label,
                "source_field": args.source_field,
                "source_format": args.source_format,
                "num_progressive_steps": args.num_progressive_steps,
                "prepared_prefixes": prepared_prefixes,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"Prepared {len(prepared_prefixes)} MMLU prefixes with tokenizer "
        f"{args.source_tokenizer_name}"
    )
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
