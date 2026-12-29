import os
import sys
from pathlib import Path

import torch
import transformers
from vllm import LLM, SamplingParams

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software.core.aime_vllm_common import (
    build_model_thinking_prefill,
    count_tokens,
    get_default_config_path,
    resolve_sampling_settings,
    split_text_into_sentences,
)
from software.core.mmlu_pro_common import (
    aggregate_metrics,
    build_output_paths,
    extract_answer,
    finalize_records,
    format_subject_summary,
    generate_cot_prompt,
    get_token_length,
    resolve_prepared_prefix_map,
    resolve_prompt_file,
    save_res,
    save_run_summary,
    select_subject_records,
    summarize_progressive_records,
)


def load_model(args):
    runtime = resolve_sampling_settings(
        config_path=args.sampling_config,
        model_name=args.model,
        decode_mode=args.decode_mode,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        gpu_memory_utilization=float(args.gpu_util) if args.gpu_util is not None else None,
        tensor_parallel_size=1,
    )
    llm = LLM(
        model=runtime["model_load_path"],
        gpu_memory_utilization=runtime["gpu_memory_utilization"],
        tensor_parallel_size=runtime["tensor_parallel_size"],
        language_model_only=True,
        enable_prefix_caching=args.enable_prefix_caching,
    )
    primary_sampling_kwargs = dict(runtime["sampling_kwargs"])
    primary_sampling_kwargs["stop"] = ["</think>"]
    primary_sampling_kwargs["n"] = args.num_samples
    args.runtime_sampling_kwargs = dict(primary_sampling_kwargs)
    args.force_answer_sampling_kwargs = {}
    tokenizer = transformers.AutoTokenizer.from_pretrained(runtime["model_load_path"])
    return (llm, {"primary": SamplingParams(**primary_sampling_kwargs)}), tokenizer


FORCE_ANSWER_PREFIX = "Based on the reasoning so far, the final answer is ("
GENERATION_RESERVE_TOKENS = 4


def maybe_apply_thinking_chat_template(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except Exception:
        return prompt


def build_model_prompt_with_prefill(
    tokenizer, model_name: str, prompt: str, run_mode: str, partial_reasoning: str
) -> str:
    base_prompt = maybe_apply_thinking_chat_template(tokenizer, prompt)
    if run_mode == "eval":
        return base_prompt
    if run_mode == "continue":
        return base_prompt + build_model_thinking_prefill(
            model_name,
            partial_reasoning,
            close_thinking=False,
            force_answer=False,
        )
    if run_mode == "force_answer":
        return (
            base_prompt
            + build_model_thinking_prefill(
                model_name,
                partial_reasoning,
                close_thinking=True,
                force_answer=True,
            ).replace(
                "Based on the reasoning so far, the final answer is: \\boxed{",
                FORCE_ANSWER_PREFIX,
            )
        )
    raise ValueError(f"Unsupported run_mode: {run_mode}")


def resolve_model_context_length_details(model_name: str):
    config = transformers.AutoConfig.from_pretrained(model_name)
    for key in ("max_position_embeddings", "model_max_length", "seq_length", "max_sequence_length"):
        value = getattr(config, key, None)
        if isinstance(value, int) and value > 0:
            return key, value
    return None, None


def resolve_prompt_token_budget(args, tokenizer):
    _, model_context_length = resolve_model_context_length_details(args.model)
    if model_context_length is None:
        return None
    return max(model_context_length - GENERATION_RESERVE_TOKENS, 0)


def truncate_prefill_to_fit_budget(
    tokenizer,
    model_name: str,
    prompt: str,
    run_mode: str,
    partial_reasoning: str,
    prompt_token_budget,
):
    if prompt_token_budget is None or not partial_reasoning:
        return partial_reasoning, False, 0
    model_prompt = build_model_prompt_with_prefill(
        tokenizer, model_name, prompt, run_mode, partial_reasoning
    )
    if count_tokens(tokenizer, model_prompt) <= prompt_token_budget:
        return partial_reasoning, False, 0
    sentences = split_text_into_sentences(tokenizer, partial_reasoning)
    if not sentences:
        return "", True, 0
    candidate_sentences = list(sentences)
    removed_sentences = 0
    while candidate_sentences:
        candidate_sentences.pop()
        removed_sentences += 1
        candidate_reasoning = " ".join(candidate_sentences).strip()
        candidate_prompt = build_model_prompt_with_prefill(
            tokenizer, model_name, prompt, run_mode, candidate_reasoning
        )
        if count_tokens(tokenizer, candidate_prompt) <= prompt_token_budget:
            return candidate_reasoning, True, removed_sentences
    return "", True, removed_sentences


def prepare_prefill_expanded_rows(test_df, args, tokenizer, prepared_prefix_map=None):
    expanded_rows = []
    prompt_token_budget = resolve_prompt_token_budget(args, tokenizer)
    truncation_count = 0
    total_questions = len(test_df)
    print(
        f"Preparing inference inputs: questions={total_questions}, "
        f"run_mode={args.run_mode}, num_progressive_steps={args.num_progressive_steps}"
    )
    for curr in test_df:
        prompt = generate_cot_prompt(curr, args.prompt_file)
        full_partial_reasoning = ""
        source_prefill_tokens = 0
        progressive_prefix_tokens = [0]
        if prepared_prefix_map is not None:
            prepared_item = prepared_prefix_map.get(int(curr["question_id"]))
            if prepared_item is None:
                raise KeyError(
                    f"Missing prepared prefixes for question_id={curr['question_id']} in "
                    f"{args.prepared_prefixes_path}."
                )
            full_partial_reasoning = prepared_item.get("full_solution", "") or ""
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
        else:
            progressive_prefixes = [""]
        for step_idx, partial_reasoning in enumerate(progressive_prefixes, start=0):
            original_partial_reasoning = partial_reasoning
            partial_reasoning, prefill_truncated, removed_sentences = truncate_prefill_to_fit_budget(
                tokenizer=tokenizer,
                model_name=args.model,
                prompt=prompt,
                run_mode=args.run_mode,
                partial_reasoning=partial_reasoning,
                prompt_token_budget=prompt_token_budget,
            )
            truncation_count += int(prefill_truncated)
            model_prompt = build_model_prompt_with_prefill(
                tokenizer, args.model, prompt, args.run_mode, partial_reasoning
            )
            expanded_rows.append(
                {
                    "curr": curr,
                    "step_idx": step_idx,
                    "num_steps": len(progressive_prefixes),
                    "source_prefill": full_partial_reasoning,
                    "source_prefill_tokens": source_prefill_tokens,
                    "original_partial_prefill": original_partial_reasoning,
                    "original_partial_prefill_tokens": (
                        progressive_prefix_tokens[step_idx]
                        if step_idx < len(progressive_prefix_tokens)
                        else None
                    ),
                    "partial_prefill": partial_reasoning,
                    "prefill_truncated": prefill_truncated,
                    "removed_sentences": removed_sentences,
                    "model_prompt": model_prompt,
                    "run_mode": "force_answer",
                }
            )
    return expanded_rows, truncation_count


def build_prefill_mode_records(expanded_rows, outputs, tokenizer, sample_idx_offset: int):
    records = []
    for idx, row in enumerate(expanded_rows):
        curr = row["curr"]
        model_input = row["model_prompt"]
        output_object = outputs[idx]
        for sample_pos, sample_output in enumerate(output_object.outputs):
            generated_text = sample_output.text
            visible_text = (generated_text or "").strip()
            records.append(
                {
                    "question_id": curr["question_id"],
                    "category": curr["category"],
                    "run_mode": row["run_mode"],
                    "sample_idx": sample_idx_offset + sample_pos + 1,
                    "model_input": model_input,
                    "model_output": generated_text,
                    "visible_output": visible_text,
                    "pred": extract_answer(visible_text),
                    "answer": curr["answer"],
                    "answer_index": curr["answer_index"],
                    "answer_choices": curr["options"],
                    "input_tokens": get_token_length(tokenizer, model_input),
                    "output_tokens": get_token_length(tokenizer, generated_text),
                    "step_idx": row["step_idx"],
                    "num_steps": row["num_steps"],
                    "source_prefill": row["source_prefill"],
                    "original_partial_prefill": row["original_partial_prefill"],
                    "partial_prefill": row["partial_prefill"],
                    "prefill_truncated": row["prefill_truncated"],
                    "removed_sentences": row["removed_sentences"],
                    "partial_prefill_tokens": count_tokens(tokenizer, row["partial_prefill"]),
                    "original_partial_prefill_tokens": row["original_partial_prefill_tokens"],
                    "source_prefill_tokens": row["source_prefill_tokens"],
                }
            )
    return records


def parse_args():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--max_tokens", type=int, default=32768)
    parser.add_argument("--prompt_file", type=str, default=str(Path("prompt_lib") / "thinking_prompt.txt"))
    parser.add_argument("--selected_subjects", "-sub", type=str, default="computer science")
    parser.add_argument("--dataset-path", type=str, default=None)
    parser.add_argument("--save_dir", "-s", type=str, default=None)
    parser.add_argument("--gpu_util", "-gu", type=str, default="0.9")
    parser.add_argument("--model", "-m", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--sampling-config", type=str, default=get_default_config_path())
    parser.add_argument("--decode-mode", type=str, choices=["sample", "greedy"], default="sample")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--min_p", type=float, default=None)
    parser.add_argument("--prepared-prefixes-path", type=str, default=None)
    parser.add_argument("--source-results-path", type=str, default=None)
    parser.add_argument("--source-tokenizer-name", type=str, default=None)
    parser.add_argument("--source-field", type=str, default="model_output")
    parser.add_argument("--source-format", type=str, choices=["auto", "deepseek", "gpt-oss"], default="auto")
    parser.add_argument("--source-model-label", type=str, default=None)
    parser.add_argument("--num-progressive-steps", type=int, default=10)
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
    args = parser.parse_args()
    args.run_mode = "force_answer"
    args.prompt_file = resolve_prompt_file(args.prompt_file)
    args.runtime_sampling_kwargs = {}
    args.force_answer_sampling_kwargs = {}
    if args.max_tokens <= 0:
        raise ValueError("--max_tokens must be a positive integer.")
    if args.num_progressive_steps <= 0:
        raise ValueError("--num-progressive-steps must be a positive integer.")
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be a positive integer.")
    if args.sample_idx_offset < 0:
        raise ValueError("--sample-idx-offset must be >= 0.")
    if not args.prepared_prefixes_path and not args.source_results_path:
        raise ValueError(
            "--prepared-prefixes-path or --source-results-path is required in force-answer mode."
        )
    return args


@torch.no_grad()
def run_force_answer(model, tokenizer, test_df, output_path, args, prepared_prefix_map):
    llm, sampling_params_map = model
    expanded_rows, truncation_count = prepare_prefill_expanded_rows(
        test_df,
        args,
        tokenizer,
        prepared_prefix_map=prepared_prefix_map,
    )
    inference_batches = [row["model_prompt"] for row in expanded_rows]
    outputs = llm.generate(inference_batches, sampling_params_map["primary"])
    records = build_prefill_mode_records(
        expanded_rows,
        outputs,
        tokenizer,
        sample_idx_offset=args.sample_idx_offset,
    )
    finalize_records(records)
    progressive_summary = summarize_progressive_records(records, args.num_progressive_steps)
    print(f"Prefill truncation summary: truncated={truncation_count}")
    save_res(records, output_path, {"progressive": progressive_summary})
    return records, progressive_summary


def run_main():
    args = parse_args()
    model, tokenizer = load_model(args)
    model_context_key, model_context_length = resolve_model_context_length_details(args.model)
    tokenizer_model_max_length = getattr(tokenizer, "model_max_length", None)
    prompt_token_budget = resolve_prompt_token_budget(args, tokenizer)
    print(
        f"Model input limit: model={args.model}, "
        f"config_key={model_context_key}, "
        f"config_max_length={model_context_length}, "
        f"tokenizer_model_max_length={tokenizer_model_max_length}, "
        f"prompt_token_budget={prompt_token_budget}"
    )

    prepared_prefix_map = resolve_prepared_prefix_map(args)
    output_path, summary_output_path = build_output_paths(args)
    selected_subjects, selected_test_df = select_subject_records(args.selected_subjects, dataset_path=args.dataset_path)
    print("selected subjects:\n" + "\n".join(selected_subjects))

    start_time = os.times().elapsed
    records, progressive_summary = run_force_answer(
        model, tokenizer, selected_test_df, output_path, args, prepared_prefix_map
    )
    elapsed_seconds = os.times().elapsed - start_time
    subject_metrics, overall_metrics = aggregate_metrics(records, elapsed_seconds)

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
