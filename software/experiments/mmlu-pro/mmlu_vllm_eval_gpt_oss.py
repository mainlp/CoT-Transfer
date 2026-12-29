import sys
import time
from pathlib import Path

import torch
from vllm import SamplingParams

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software.core.aime_vllm_common import count_tokens
from software.core.aime_vllm_gpt_oss_common import (
    GPT_OSS_FINAL_BRIDGE_MARKER,
    extract_gpt_oss_analysis_prefix,
)
from software.core.mmlu_pro_common import (
    aggregate_metrics,
    finalize_records,
    format_subject_summary,
    generate_cot_prompt,
    save_res,
    select_subject_records,
)
from software.core.mmlu_pro_gpt_oss_common import (
    FORCE_ANSWER_MAX_TOKENS,
    batch_inference,
    build_eval_prompt_text,
    build_output_paths,
    build_force_answer_prompt_text,
    build_runtime,
    parse_args,
    resolve_force_answer_prompt_token_budget,
    save_run_summary,
    truncate_force_answer_prefill_to_fit_budget,
)


def build_sampling_params(
    base_sampling_params: SamplingParams,
    *,
    max_tokens: int,
    stop: list[str] | None = None,
) -> SamplingParams:
    return SamplingParams(
        max_tokens=max_tokens,
        temperature=base_sampling_params.temperature,
        top_p=base_sampling_params.top_p,
        stop_token_ids=base_sampling_params.stop_token_ids,
        stop=stop,
    )


def batch_generate_reasoning(llm, sampling_params, prompts_with_meta, encoding):
    prompt_payloads = [{"prompt": each["prompt_text"]} for each in prompts_with_meta]
    outputs = llm.generate(prompt_payloads, sampling_params)
    response_batch = []
    analysis_batch = []

    for output in outputs:
        generated = output.outputs[0]
        output_text = encoding.decode_utf8(generated.token_ids)
        partial_analysis, _ = extract_gpt_oss_analysis_prefix(output_text)
        response_batch.append(output_text)
        analysis_batch.append(partial_analysis)

    return analysis_batch, response_batch


@torch.no_grad()
def run_eval(model, tokenizer, test_df, output_path, args, encoding, system_message):
    llm, base_sampling_params = model
    reasoning_sampling_params = build_sampling_params(
        base_sampling_params,
        max_tokens=args.max_tokens,
        stop=[GPT_OSS_FINAL_BRIDGE_MARKER],
    )
    force_answer_sampling_params = build_sampling_params(
        base_sampling_params,
        max_tokens=FORCE_ANSWER_MAX_TOKENS,
    )
    force_answer_prompt_token_budget = resolve_force_answer_prompt_token_budget(
        args, tokenizer
    )

    unique_reasoning_prompts = []
    reasoning_prompt_to_index = {}
    reasoning_rows = []
    for curr in test_df:
        prompt = generate_cot_prompt(curr, args.prompt_file)
        prompt_text = build_eval_prompt_text(prompt, args, encoding, system_message)
        reasoning_index = reasoning_prompt_to_index.get(prompt_text)
        if reasoning_index is None:
            reasoning_index = len(unique_reasoning_prompts)
            unique_reasoning_prompts.append({"prompt_text": prompt_text})
            reasoning_prompt_to_index[prompt_text] = reasoning_index
        reasoning_rows.append(
            {
                "curr": curr,
                "prompt": prompt,
                "prompt_text": prompt_text,
                "input_text": prompt_text,
                "reasoning_inference_index": reasoning_index,
            }
        )

    reasoning_batch, first_pass_response_batch = batch_generate_reasoning(
        llm, reasoning_sampling_params, unique_reasoning_prompts, encoding
    )

    unique_force_answer_prompts = []
    force_answer_prompt_to_index = {}
    force_answer_rows = []
    for meta in reasoning_rows:
        reasoning_index = meta["reasoning_inference_index"]
        partial_analysis, prefill_truncated, removed_sentences = (
            truncate_force_answer_prefill_to_fit_budget(
                tokenizer=tokenizer,
                prompt=meta["prompt"],
                args=args,
                encoding=encoding,
                system_message=system_message,
                partial_analysis=reasoning_batch[reasoning_index],
                prompt_token_budget=force_answer_prompt_token_budget,
            )
        )
        force_answer_prompt = build_force_answer_prompt_text(
            meta["prompt"],
            args,
            encoding,
            system_message,
            partial_analysis,
        )
        force_answer_index = force_answer_prompt_to_index.get(force_answer_prompt)
        reused_force_answer_generation = force_answer_index is not None
        if force_answer_index is None:
            force_answer_index = len(unique_force_answer_prompts)
            unique_force_answer_prompts.append({"prompt_text": force_answer_prompt})
            force_answer_prompt_to_index[force_answer_prompt] = force_answer_index
        force_answer_rows.append(
            {
                **meta,
                "full_cot": reasoning_batch[reasoning_index],
                "first_pass_output": first_pass_response_batch[reasoning_index],
                "force_answer_prompt": force_answer_prompt,
                "force_answer_prefill": partial_analysis,
                "force_answer_prefill_truncated": prefill_truncated,
                "force_answer_removed_sentences": removed_sentences,
                "force_answer_inference_index": force_answer_index,
                "reused_force_answer_generation": reused_force_answer_generation,
            }
        )

    pred_batch, response_batch, final_batch, _, _ = batch_inference(
        llm,
        force_answer_sampling_params,
        unique_force_answer_prompts,
        encoding,
        "force_answer",
    )

    records = []
    for meta in force_answer_rows:
        curr = meta["curr"]
        force_answer_index = meta["force_answer_inference_index"]
        records.append(
            {
                "question_id": curr["question_id"],
                "category": curr["category"],
                "run_mode": "full",
                "model_input": meta["input_text"],
                "model_output": meta["first_pass_output"],
                "full_cot": meta["full_cot"],
                "full_cot_tokens": count_tokens(tokenizer, meta["full_cot"]),
                "force_answer_input": meta["force_answer_prompt"],
                "force_answer_output": response_batch[force_answer_index],
                "force_answer_prefill": meta["force_answer_prefill"],
                "force_answer_prefill_tokens": count_tokens(
                    tokenizer, meta["force_answer_prefill"]
                ),
                "force_answer_prefill_truncated": meta["force_answer_prefill_truncated"],
                "force_answer_removed_sentences": meta["force_answer_removed_sentences"],
                "reused_force_answer_generation": meta["reused_force_answer_generation"],
                "final_output": final_batch[force_answer_index],
                "visible_output": final_batch[force_answer_index],
                "pred": pred_batch[force_answer_index],
                "answer": curr["answer"],
                "answer_index": curr["answer_index"],
                "answer_choices": curr["options"],
                "first_pass_input_tokens": count_tokens(tokenizer, meta["input_text"]),
                "first_pass_output_tokens": count_tokens(tokenizer, meta["first_pass_output"]),
                "force_answer_input_tokens": count_tokens(tokenizer, meta["force_answer_prompt"]),
                "force_answer_output_tokens": count_tokens(
                    tokenizer, response_batch[force_answer_index]
                ),
                "input_tokens": (
                    count_tokens(tokenizer, meta["input_text"])
                    + count_tokens(tokenizer, meta["force_answer_prompt"])
                ),
                "output_tokens": (
                    count_tokens(tokenizer, meta["first_pass_output"])
                    + count_tokens(tokenizer, response_batch[force_answer_index])
                ),
            }
        )
    finalize_records(records)
    save_res(records, output_path)
    return records


def run_main():
    args = parse_args("eval")
    model, tokenizer, encoding, system_message = build_runtime(args)
    output_path, summary_output_path = build_output_paths(args)
    selected_subjects, selected_test_df = select_subject_records(args.selected_subjects, dataset_path=args.dataset_path)
    print("selected subjects:\n" + "\n".join(selected_subjects))
    start = time.perf_counter()
    records = run_eval(
        model, tokenizer, selected_test_df, output_path, args, encoding, system_message
    )
    elapsed = time.perf_counter() - start
    subject_metrics, overall_metrics = aggregate_metrics(records, elapsed)
    for subject in selected_subjects:
        print(format_subject_summary(subject, subject_metrics[subject]))
    save_run_summary(subject_metrics, overall_metrics, summary_output_path, args, None)
    print(
        f"overall: questions={overall_metrics['question_count']}, "
        f"acc={overall_metrics['accuracy']:.4f}"
    )
    print(f"summary saved to {summary_output_path}")


if __name__ == "__main__":
    run_main()
