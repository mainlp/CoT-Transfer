import argparse
import os
import sys
from pathlib import Path

import torch
import transformers
from vllm import LLM, SamplingParams

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from software.core.aime_vllm_common import get_default_config_path, resolve_sampling_settings
from software.core.mmlu_pro_common import (
    aggregate_metrics,
    build_output_paths,
    extract_answer,
    finalize_records,
    format_subject_summary,
    generate_cot_prompt,
    get_token_length,
    resolve_prompt_file,
    save_res,
    save_run_summary,
    select_subject_records,
)


FULL_RUN_MODE = "full"


def normalize_run_mode(run_mode: str) -> str:
    if run_mode == "eval":
        return FULL_RUN_MODE
    return run_mode


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_tokens", type=int, default=32768)
    parser.add_argument("--prompt_file", type=str, default=str(Path("prompt_lib") / "thinking_prompt.txt"))
    parser.add_argument("--selected_subjects", "-sub", type=str, default="computer science")
    parser.add_argument("--dataset-path", type=str, default=None)
    parser.add_argument("--save_dir", "-s", type=str, default=None)
    parser.add_argument("--gpu_util", "-gu", type=str, default="0.9")
    parser.add_argument("--model", "-m", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--config", type=str, default=get_default_config_path())
    parser.add_argument(
        "--decode-mode",
        type=str,
        choices=["config", "greedy"],
        default="config",
    )
    parser.add_argument(
        "--run-mode",
        type=str,
        choices=[FULL_RUN_MODE, "eval"],
        default=FULL_RUN_MODE,
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()
    args.run_mode = normalize_run_mode(args.run_mode)
    args.prompt_file = resolve_prompt_file(args.prompt_file)
    args.runtime_sampling_kwargs = {}
    args.force_answer_sampling_kwargs = {}
    if args.max_tokens <= 0:
        raise ValueError("--max_tokens must be a positive integer.")
    return args


def load_model(args):
    runtime = resolve_sampling_settings(
        config_path=args.config,
        model_name=args.model,
        decode_mode=args.decode_mode,
        max_tokens=args.max_tokens,
        gpu_memory_utilization=float(args.gpu_util) if args.gpu_util is not None else None,
        tensor_parallel_size=1,
        temperature=None,
        top_p=None,
        top_k=None,
        min_p=None,
    )
    llm = LLM(
        model=runtime["model_load_path"],
        gpu_memory_utilization=runtime["gpu_memory_utilization"],
        tensor_parallel_size=runtime["tensor_parallel_size"],
        language_model_only=True,
        enable_prefix_caching=args.enable_prefix_caching,
    )
    sampling_kwargs = dict(runtime["sampling_kwargs"])
    args.runtime_sampling_kwargs = dict(sampling_kwargs)
    tokenizer = transformers.AutoTokenizer.from_pretrained(runtime["model_load_path"])
    sampling_params = SamplingParams(**sampling_kwargs)
    return (llm, sampling_params), tokenizer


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


def batch_inference(llm, sampling_params, inference_batches):
    outputs = llm.generate(inference_batches, sampling_params)
    pred_batch = []
    response_batch = []
    visible_batch = []
    for output in outputs:
        generated_text = output.outputs[0].text
        visible_text = generated_text.strip()
        response_batch.append(generated_text)
        visible_batch.append(visible_text)
        pred_batch.append(extract_answer(visible_text))
    return pred_batch, response_batch, visible_batch


@torch.no_grad()
def run_full_eval(model, tokenizer, test_df, output_path, args):
    llm, sampling_params = model

    unique_inference_batches = []
    prompt_to_inference_index = {}
    eval_rows = []

    for curr in test_df:
        prompt = generate_cot_prompt(curr, args.prompt_file)
        model_prompt = maybe_apply_thinking_chat_template(tokenizer, prompt)
        inference_index = prompt_to_inference_index.get(model_prompt)
        reused_generation = inference_index is not None
        if inference_index is None:
            inference_index = len(unique_inference_batches)
            unique_inference_batches.append(model_prompt)
            prompt_to_inference_index[model_prompt] = inference_index
        eval_rows.append(
            {
                "curr": curr,
                "model_prompt": model_prompt,
                "inference_index": inference_index,
                "reused_generation": reused_generation,
            }
        )

    pred_batch, response_batch, visible_batch = batch_inference(
        llm,
        sampling_params,
        unique_inference_batches,
    )

    records = []
    for row in eval_rows:
        curr = row["curr"]
        inference_index = row["inference_index"]
        records.append(
            {
                "question_id": curr["question_id"],
                "category": curr["category"],
                "run_mode": args.run_mode,
                "model_input": row["model_prompt"],
                "model_output": response_batch[inference_index],
                "visible_output": visible_batch[inference_index],
                "pred": pred_batch[inference_index],
                "answer": curr["answer"],
                "answer_index": curr["answer_index"],
                "answer_choices": curr["options"],
                "input_tokens": get_token_length(tokenizer, row["model_prompt"]),
                "output_tokens": get_token_length(
                    tokenizer, response_batch[inference_index]
                ),
            }
        )

    finalize_records(records)
    save_res(
        records,
        output_path,
        extra_payload={"model_name": args.model, "run_mode": args.run_mode},
    )
    return records


def run_main():
    args = parse_args()
    model, tokenizer = load_model(args)

    output_path, summary_output_path = build_output_paths(args)
    selected_subjects, selected_test_df = select_subject_records(args.selected_subjects, dataset_path=args.dataset_path)
    print("selected subjects:\n" + "\n".join(selected_subjects))

    start_time = os.times().elapsed
    records = run_full_eval(model, tokenizer, selected_test_df, output_path, args)
    elapsed_seconds = os.times().elapsed - start_time
    subject_metrics, overall_metrics = aggregate_metrics(records, elapsed_seconds)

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
