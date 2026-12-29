import sys
import time

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software.core.aime_vllm_common import count_tokens
from software.core.aime_vllm_gpt_oss_common import extract_text_after_gpt_oss_final_channel
from software.core.mmlu_pro_common import (
    aggregate_metrics,
    finalize_records,
    format_subject_summary,
    generate_cot_prompt,
    save_res,
    select_subject_records,
    summarize_progressive_records,
)
from software.core.mmlu_pro_gpt_oss_common import (
    build_gpt_oss_prefill_ids,
    build_output_paths,
    build_prompt_text,
    build_runtime,
    parse_args,
    resolve_prompt_token_budget,
    resolve_prepared_prefix_map,
    save_run_summary,
    truncate_prefill_to_fit_budget,
)


def resolve_continue_prompt_token_budget(args, tokenizer, encoding, system_message):
    base_budget = resolve_prompt_token_budget(args, tokenizer)
    if base_budget is None:
        return None

    # Keep continue prefill length aligned with force-answer usable budget:
    # reserve = generation reserve(4) + force-answer scaffold tokens.
    dummy_prompt = "budget_dummy_prompt"
    continue_text = build_prompt_text(
        dummy_prompt,
        args,
        encoding,
        system_message,
        "",
        run_mode="continue",
    )
    force_text = build_prompt_text(
        dummy_prompt,
        args,
        encoding,
        system_message,
        "",
        run_mode="force_answer",
    )
    continue_ids = build_gpt_oss_prefill_ids(
        encoding=encoding,
        system_message=system_message,
        prompt_text=continue_text,
    )
    force_ids = build_gpt_oss_prefill_ids(
        encoding=encoding,
        system_message=system_message,
        prompt_text=force_text,
    )
    force_scaffold_tokens = max(len(force_ids) - len(continue_ids), 0)
    return max(base_budget - force_scaffold_tokens, 0)


@torch.no_grad()
def run_continue(model, tokenizer, test_df, output_path, args, encoding, system_message, prepared_prefix_map):
    llm, sampling_params = model
    prompt_token_budget = resolve_continue_prompt_token_budget(
        args,
        tokenizer,
        encoding,
        system_message,
    )
    truncation_count = 0
    skipped_continue_count = 0
    skipped_continue_due_to_context_count = 0
    total_trimmed_reasoning_tokens = 0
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

        for step_idx, partial_analysis in enumerate(progressive_prefixes, start=1):
            original_partial_analysis = partial_analysis
            original_partial_tokens = (
                progressive_prefix_tokens[step_idx - 1]
                if step_idx - 1 < len(progressive_prefix_tokens)
                else None
            )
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
            if prefill_truncated and original_partial_tokens is not None:
                trimmed_tokens = original_partial_tokens - count_tokens(tokenizer, partial_analysis)
                total_trimmed_reasoning_tokens += trimmed_tokens
            prompt_text = build_prompt_text(prompt, args, encoding, system_message, partial_analysis)
            if prompt_token_budget is not None:
                prompt_token_ids = build_gpt_oss_prefill_ids(
                    encoding=encoding,
                    system_message=system_message,
                    prompt_text=prompt_text,
                )
                if len(prompt_token_ids) > prompt_token_budget:
                    skipped_continue_count += 1
                    skipped_continue_due_to_context_count += 1
                    continue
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
                    "original_partial_prefill_tokens": original_partial_tokens,
                    "partial_prefill": partial_analysis,
                    "prefill_truncated": prefill_truncated,
                    "removed_sentences": removed_sentences,
                    "continue_was_skipped": False,
                    "continue_skip_reason": None,
                }
            )

    prompt_payloads = [{"prompt": each["prompt_text"]} for each in prompts_with_meta]
    outputs = llm.generate(prompt_payloads, sampling_params)
    records = []
    for output_object, meta in zip(outputs, prompts_with_meta):
        curr = meta["curr"]
        input_tokens = len(getattr(output_object, "prompt_token_ids", None) or [])
        for sample_pos, generated in enumerate(output_object.outputs):
            output_text = encoding.decode_utf8(generated.token_ids)
            final_output = extract_text_after_gpt_oss_final_channel(output_text)
            records.append(
                {
                    "question_id": curr["question_id"],
                    "category": curr["category"],
                    "run_mode": "continue",
                    "sample_idx": sample_pos + 1 + int(args.sample_idx_offset),
                    "model_input": meta["input_text"],
                    "model_output": output_text,
                    "final_output": final_output,
                    "pred": extract_answer(final_output),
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
                    "continue_was_skipped": meta["continue_was_skipped"],
                    "continue_skip_reason": meta["continue_skip_reason"],
                }
            )
    finalize_records(records)
    print(f"Prefill truncation summary: truncated={truncation_count}")
    if skipped_continue_count:
        print(
            f"Continue skipped due to context overflow: "
            f"{skipped_continue_count}/{len(test_df) * args.num_progressive_steps}"
        )
    if truncation_count:
        print(
            f"Prefill truncated to fit context: {truncation_count}/{len(records)} "
            f"(trimmed_reasoning_tokens={total_trimmed_reasoning_tokens})"
        )
    progressive_summary = summarize_progressive_records(
        records,
        args.num_progressive_steps,
        expected_total_per_step=len(test_df) * int(args.num_samples),
    )
    save_res(
        records,
        output_path,
        {
            "progressive": progressive_summary,
            "num_samples": args.num_samples,
            "sample_idx_offset": args.sample_idx_offset,
        },
    )
    return records, progressive_summary


def run_main():
    args = parse_args("continue")
    if not args.prepared_prefixes_path:
        raise ValueError("--prepared-prefixes-path is required in continue mode.")
    model, tokenizer, encoding, system_message = build_runtime(args)
    prepared_prefix_map = resolve_prepared_prefix_map(args)
    output_path, summary_output_path = build_output_paths(args)
    selected_subjects, selected_test_df = select_subject_records(args.selected_subjects, dataset_path=args.dataset_path)
    print("selected subjects:\n" + "\n".join(selected_subjects))
    start = time.perf_counter()
    records, progressive_summary = run_continue(
        model, tokenizer, selected_test_df, output_path, args, encoding, system_message, prepared_prefix_map
    )
    elapsed = time.perf_counter() - start
    subject_metrics, overall_metrics = aggregate_metrics(records, elapsed)
    for subject in selected_subjects:
        print(format_subject_summary(subject, subject_metrics[subject]))
    print("\nAccuracy by step:")
    for step_name, accuracy in progressive_summary["accuracy_by_step"].items():
        step_total = progressive_summary["num_total_by_step"][step_name]
        print(
            f"  {step_name}: "
            f"{progressive_summary['num_correct_by_step'][step_name]}/"
            f"{step_total} = {accuracy:.4f}"
        )
    save_run_summary(subject_metrics, overall_metrics, summary_output_path, args, progressive_summary)
    print(
        f"overall: questions={overall_metrics['question_count']}, "
        f"acc={overall_metrics['accuracy']:.4f}"
    )
    print(f"summary saved to {summary_output_path}")


if __name__ == "__main__":
    run_main()
