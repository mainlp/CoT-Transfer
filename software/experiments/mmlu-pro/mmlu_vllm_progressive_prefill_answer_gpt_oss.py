import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software.core.aime_vllm_common import count_tokens
from software.core.mmlu_pro_common import (
    aggregate_metrics,
    extract_answer,
    finalize_records,
    format_subject_summary,
    generate_cot_prompt,
    save_res,
    select_subject_records,
    summarize_progressive_records,
)
from software.core.mmlu_pro_gpt_oss_common import (
    build_output_paths,
    build_prompt_text,
    build_runtime,
    parse_args,
    resolve_prompt_token_budget,
    resolve_prepared_prefix_map,
    save_run_summary,
    truncate_prefill_to_fit_budget,
)


@torch.no_grad()
def run_force_answer(model, tokenizer, test_df, output_path, args, encoding, system_message, prepared_prefix_map):
    llm, sampling_params = model
    prompt_token_budget = resolve_prompt_token_budget(args, tokenizer)
    truncation_count = 0
    prompts_with_meta = []

    for curr in test_df:
        prompt = generate_cot_prompt(curr, args.prompt_file)
        prepared_item = prepared_prefix_map.get(int(curr["question_id"]))
        if prepared_item is None:
            raise KeyError(
                f"Missing prepared prefixes for question_id={curr['question_id']} in "
                f"{args.prepared_prefixes_path}."
            )
        full_partial_analysis = prepared_item.get("full_solution", "") or ""
        source_prefill_tokens = prepared_item.get("full_solution_tokens", 0)
        progressive_prefixes = prepared_item.get("progressive_solutions", [])
        progressive_prefix_tokens = prepared_item.get("progressive_solution_tokens", [])
        if len(progressive_prefixes) != args.num_progressive_steps:
            raise ValueError(
                f"question_id={curr['question_id']} has {len(progressive_prefixes)} "
                f"prepared steps, expected {args.num_progressive_steps}."
            )
        # step 0: empty CoT
        progressive_prefixes = ["", *progressive_prefixes]
        progressive_prefix_tokens = [0, *progressive_prefix_tokens]

        for step_idx, partial_analysis in enumerate(progressive_prefixes, start=0):
            original_partial_analysis = partial_analysis
            partial_analysis, prefill_truncated, removed_sentences = truncate_prefill_to_fit_budget(
                tokenizer=tokenizer,
                prompt=prompt,
                args=args,
                encoding=encoding,
                system_message=system_message,
                partial_analysis=partial_analysis,
                prompt_token_budget=prompt_token_budget,
            )
            truncation_count += int(prefill_truncated)
            prompt_text = build_prompt_text(prompt, args, encoding, system_message, partial_analysis)
            prompts_with_meta.append(
                {
                    "curr": curr,
                    "step_idx": step_idx,
                    "num_steps": len(progressive_prefixes),
                    "prompt_text": prompt_text,
                    "input_text": prompt_text,
                    "source_prefill": full_partial_analysis,
                    "source_prefill_tokens": source_prefill_tokens,
                    "original_partial_prefill": original_partial_analysis,
                    "original_partial_prefill_tokens": progressive_prefix_tokens[step_idx],
                    "partial_prefill": partial_analysis,
                    "prefill_truncated": prefill_truncated,
                    "removed_sentences": removed_sentences,
                }
            )

    prompt_payloads = [{"prompt": each["prompt_text"]} for each in prompts_with_meta]
    outputs = llm.generate(prompt_payloads, sampling_params)
    records = []
    for j, meta in enumerate(prompts_with_meta):
        curr = meta["curr"]
        output_object = outputs[j]
        input_tokens = len(getattr(output_object, "prompt_token_ids", None) or [])
        for sample_pos, generated in enumerate(output_object.outputs):
            output_text = encoding.decode_utf8(generated.token_ids)
            answer_region = (generated.text or "").strip()
            records.append(
                {
                    "question_id": curr["question_id"],
                    "category": curr["category"],
                    "run_mode": "force_answer",
                    "sample_idx": args.sample_idx_offset + sample_pos + 1,
                    "model_input": meta["input_text"],
                    "model_output": output_text,
                    "final_output": answer_region,
                    "pred": extract_answer(answer_region),
                    "answer": curr["answer"],
                    "answer_index": curr["answer_index"],
                    "answer_choices": curr["options"],
                    "input_tokens": input_tokens,
                    "output_tokens": len(generated.token_ids),
                    "step_idx": meta["step_idx"],
                    "num_steps": meta["num_steps"],
                    "source_prefill": meta["source_prefill"],
                    "original_partial_prefill": meta["original_partial_prefill"],
                    "partial_prefill": meta["partial_prefill"],
                    "prefill_truncated": meta["prefill_truncated"],
                    "removed_sentences": meta["removed_sentences"],
                    "partial_prefill_tokens": count_tokens(tokenizer, meta["partial_prefill"]),
                    "original_partial_prefill_tokens": meta["original_partial_prefill_tokens"],
                    "source_prefill_tokens": meta["source_prefill_tokens"],
                }
            )
    finalize_records(records)
    print(f"Prefill truncation summary: truncated={truncation_count}")
    progressive_summary = summarize_progressive_records(records, args.num_progressive_steps)
    save_res(records, output_path, {"progressive": progressive_summary})
    return records, progressive_summary


def run_main():
    args = parse_args("force_answer")
    if not args.prepared_prefixes_path:
        raise ValueError("--prepared-prefixes-path is required in force-answer mode.")
    model, tokenizer, encoding, system_message = build_runtime(args)
    prepared_prefix_map = resolve_prepared_prefix_map(args)
    output_path, summary_output_path = build_output_paths(args)
    selected_subjects, selected_test_df = select_subject_records(args.selected_subjects, dataset_path=args.dataset_path)
    print("selected subjects:\n" + "\n".join(selected_subjects))
    start = time.perf_counter()
    records, progressive_summary = run_force_answer(
        model, tokenizer, selected_test_df, output_path, args, encoding, system_message, prepared_prefix_map
    )
    elapsed = time.perf_counter() - start
    subject_metrics, overall_metrics = aggregate_metrics(records, elapsed)
    for subject in selected_subjects:
        print(format_subject_summary(subject, subject_metrics[subject]))
    print("\nAccuracy by step:")
    for step_name, accuracy in progressive_summary["accuracy_by_step"].items():
        print(
            f"  {step_name}: "
            f"{progressive_summary['num_correct_by_step'][step_name]}/"
            f"{progressive_summary['num_total_per_step']} = {accuracy:.4f}"
        )
    save_run_summary(subject_metrics, overall_metrics, summary_output_path, args, progressive_summary)
    print(
        f"overall: questions={overall_metrics['question_count']}, "
        f"acc={overall_metrics['accuracy']:.4f}"
    )
    print(f"summary saved to {summary_output_path}")


if __name__ == "__main__":
    run_main()
