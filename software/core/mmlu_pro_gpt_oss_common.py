import argparse
import json
import os
import time
from pathlib import Path
from typing import Optional

import transformers
from vllm import LLM, SamplingParams

from software.core.aime_vllm_common import split_text_into_sentences
from software.core.aime_vllm_gpt_oss_common import (
    GPT_OSS_ANALYSIS_MARKER,
    GPT_OSS_FINAL_BRIDGE_MARKER,
    build_gpt_oss_analysis_suffix,
    build_gpt_oss_encoding,
    build_gpt_oss_prefill_ids,
    extract_text_after_gpt_oss_final_channel,
    validate_gpt_oss_reasoning_input,
)
from software.core.mmlu_pro_common import (
    DEFAULT_SUBJECTS,
    build_default_output_path,
    build_result_stem,
    extract_answer,
    format_subject_summary,
    normalize_label,
    REASONING_ROOT,
    resolve_prompt_file,
)


FORCE_ANSWER_PREFIX = "Based on the reasoning so far, the answer is ("
FORCE_ANSWER_MAX_TOKENS = 4


def load_model(args, stop_token_ids):
    generation_max_tokens = (
        FORCE_ANSWER_MAX_TOKENS if args.run_mode == "force_answer" else args.max_tokens
    )
    llm = LLM(
        model=args.model,
        gpu_memory_utilization=float(args.gpu_util),
        tensor_parallel_size=1,
        enable_prefix_caching=args.enable_prefix_caching,
    )
    sampling_params = SamplingParams(
        max_tokens=generation_max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        n=args.num_samples,
        stop_token_ids=stop_token_ids,
    )
    return llm, sampling_params


def get_source_model_label(args) -> str:
    if args.source_model_label:
        return args.source_model_label
    return "source"


def args_generate_path(input_args):
    scoring_method = build_result_stem(input_args)
    model_name = input_args.model.split("/")[-1]
    subjects = normalize_label(input_args.selected_subjects.replace(",", "-"))
    return [model_name, scoring_method, subjects]


def load_prepared_prefix_map(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    prepared_map = {}
    for item in payload.get("prepared_prefixes", []):
        question_id = item.get("question_id")
        if question_id is None:
            continue
        prepared_map[int(question_id)] = item
    return payload, prepared_map


def build_gpt_oss_mmlu_forced_suffix(partial_analysis: str) -> str:
    partial_analysis = (partial_analysis or "").strip()
    suffix = GPT_OSS_ANALYSIS_MARKER
    if partial_analysis:
        suffix += partial_analysis
    suffix += GPT_OSS_FINAL_BRIDGE_MARKER + FORCE_ANSWER_PREFIX
    return suffix


def build_prompt_text(
    prompt: str,
    args,
    encoding,
    system_message,
    partial_analysis: str,
    run_mode: Optional[str] = None,
):
    effective_run_mode = run_mode or args.run_mode
    base_prompt = encoding.decode_utf8(
        build_gpt_oss_prefill_ids(
            encoding=encoding,
            system_message=system_message,
            prompt_text=prompt,
        )
    )
    if effective_run_mode == "eval":
        return base_prompt
    if effective_run_mode == "continue":
        prompt_text = base_prompt + build_gpt_oss_analysis_suffix(partial_analysis)
        validate_gpt_oss_reasoning_input(prompt_text, effective_run_mode)
        return prompt_text
    if effective_run_mode == "force_answer":
        prompt_text = base_prompt + build_gpt_oss_mmlu_forced_suffix(partial_analysis)
        validate_gpt_oss_reasoning_input(
            prompt_text,
            effective_run_mode,
            require_forced_answer_prefix=FORCE_ANSWER_PREFIX,
        )
        return prompt_text
    raise ValueError(f"Unsupported run_mode: {effective_run_mode}")


def build_eval_prompt_text(prompt: str, args, encoding, system_message) -> str:
    return build_prompt_text(
        prompt,
        args,
        encoding,
        system_message,
        "",
        run_mode="eval",
    )


def build_force_answer_prompt_text(
    prompt: str,
    args,
    encoding,
    system_message,
    partial_analysis: str,
) -> str:
    return build_prompt_text(
        prompt,
        args,
        encoding,
        system_message,
        partial_analysis,
        run_mode="force_answer",
    )


def resolve_force_answer_prompt_token_budget(args, tokenizer) -> int | None:
    return resolve_prompt_token_budget(args, tokenizer, run_mode="force_answer")


def truncate_force_answer_prefill_to_fit_budget(
    tokenizer,
    prompt: str,
    args,
    encoding,
    system_message,
    partial_analysis: str,
    prompt_token_budget: int | None,
):
    return truncate_prefill_to_fit_budget(
        tokenizer=tokenizer,
        prompt=prompt,
        args=args,
        encoding=encoding,
        system_message=system_message,
        partial_analysis=partial_analysis,
        prompt_token_budget=prompt_token_budget,
        run_mode="force_answer",
    )


def resolve_prompt_token_budget(args, tokenizer, run_mode: Optional[str] = None) -> int | None:
    effective_run_mode = run_mode or args.run_mode
    config = transformers.AutoConfig.from_pretrained(args.model)
    candidates = []
    for key in (
        "max_position_embeddings",
        "model_max_length",
        "seq_length",
        "max_sequence_length",
    ):
        value = getattr(config, key, None)
        if isinstance(value, int) and value > 0:
            candidates.append(value)
    tokenizer_limit = getattr(tokenizer, "model_max_length", None)
    if isinstance(tokenizer_limit, int) and 0 < tokenizer_limit < 10**9:
        candidates.append(tokenizer_limit)
    model_context_length = min(candidates) if candidates else None
    if model_context_length is None:
        return None
    generation_token_reserve = (
        args.max_tokens if effective_run_mode == "eval" else FORCE_ANSWER_MAX_TOKENS
    )
    return max(model_context_length - generation_token_reserve, 0)


def truncate_prefill_to_fit_budget(
    tokenizer,
    prompt: str,
    args,
    encoding,
    system_message,
    partial_analysis: str,
    prompt_token_budget: int | None,
    run_mode: Optional[str] = None,
):
    effective_run_mode = run_mode or args.run_mode
    if prompt_token_budget is None or not partial_analysis:
        return partial_analysis, False, 0

    prompt_text = build_prompt_text(
        prompt,
        args,
        encoding,
        system_message,
        partial_analysis,
        run_mode=effective_run_mode,
    )
    prompt_token_ids = build_gpt_oss_prefill_ids(
        encoding=encoding,
        system_message=system_message,
        prompt_text=prompt_text,
    )
    if len(prompt_token_ids) <= prompt_token_budget:
        return partial_analysis, False, 0

    sentences = split_text_into_sentences(tokenizer, partial_analysis)
    if not sentences:
        return "", True, 0

    candidate_sentences = list(sentences)
    removed_sentences = 0
    while candidate_sentences:
        candidate_sentences.pop()
        removed_sentences += 1
        candidate_analysis = " ".join(candidate_sentences).strip()
        candidate_prompt_text = build_prompt_text(
            prompt,
            args,
            encoding,
            system_message,
            candidate_analysis,
            run_mode=effective_run_mode,
        )
        candidate_prompt_token_ids = build_gpt_oss_prefill_ids(
            encoding=encoding,
            system_message=system_message,
            prompt_text=candidate_prompt_text,
        )
        if len(candidate_prompt_token_ids) <= prompt_token_budget:
            return candidate_analysis, True, removed_sentences
    return "", True, removed_sentences


def batch_inference(llm, sampling_params, prompts_with_meta, encoding, run_mode: str):
    prompt_payloads = [{"prompt": each["prompt_text"]} for each in prompts_with_meta]
    outputs = llm.generate(prompt_payloads, sampling_params)
    response_batch = []
    final_response_batch = []
    pred_batch = []
    input_token_count_batch = []
    output_token_count_batch = []

    for output in outputs:
        generated = output.outputs[0]
        output_text = encoding.decode_utf8(generated.token_ids)
        if run_mode == "force_answer":
            answer_region = (generated.text or "").strip()
        else:
            answer_region = extract_text_after_gpt_oss_final_channel(output_text)
        response_batch.append(output_text)
        final_response_batch.append(answer_region)
        pred_batch.append(extract_answer(answer_region))
        input_token_count_batch.append(len(getattr(output, "prompt_token_ids", None) or []))
        output_token_count_batch.append(len(generated.token_ids))

    return (
        pred_batch,
        response_batch,
        final_response_batch,
        input_token_count_batch,
        output_token_count_batch,
    )


def parse_args(run_mode: str):
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_tokens", type=int, default=32768)
    parser.add_argument(
        "--prompt_file",
        type=str,
        default=str(Path("prompt_lib") / "thinking_prompt.txt"),
    )
    parser.add_argument("--selected_subjects", "-sub", type=str, default=DEFAULT_SUBJECTS)
    parser.add_argument("--dataset-path", type=str, default=None)
    parser.add_argument("--save_dir", "-s", type=str, default=None)
    parser.add_argument("--gpu_util", "-gu", type=str, default="0.9")
    parser.add_argument("--model", "-m", type=str, default="openai/gpt-oss-20b")
    parser.add_argument("--reasoning_effort", type=str, default="medium")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature for GPT-OSS generation.",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.95,
        help="Nucleus sampling top_p for GPT-OSS generation.",
    )
    parser.add_argument("--prepared-prefixes-path", type=str, default=None)
    parser.add_argument("--source-model-label", type=str, default=None)
    parser.add_argument("--num-progressive-steps", type=int, default=10)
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
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()
    args.run_mode = run_mode
    args.prompt_file = resolve_prompt_file(args.prompt_file)
    if args.max_tokens <= 0:
        raise ValueError("--max_tokens must be a positive integer.")
    if args.reasoning_effort not in {"low", "medium", "high"}:
        raise ValueError("--reasoning_effort must be one of: low, medium, high.")
    if args.temperature < 0:
        raise ValueError("--temperature must be >= 0.")
    if not (0 < args.top_p <= 1):
        raise ValueError("--top_p must be in (0, 1].")
    if args.num_progressive_steps <= 0:
        raise ValueError("--num-progressive-steps must be a positive integer.")
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be a positive integer.")
    if args.sample_idx_offset < 0:
        raise ValueError("--sample-idx-offset must be >= 0.")
    return args


def build_output_paths(args):
    base_save_dir = args.save_dir or str(REASONING_ROOT / "runs" / "mmlu-pro")
    os.makedirs(base_save_dir, exist_ok=True)
    path_parts = args_generate_path(args)
    model_name = path_parts[0]
    subject_label = path_parts[-1]
    result_stem = path_parts[1]
    file_prefix = f"{model_name}_vllm_mmlu_pro_{subject_label}_{result_stem}"
    time_str = time.strftime("%m-%d_%H-%M", time.localtime())
    save_summary_dir = os.path.join(base_save_dir, "summary")
    os.makedirs(save_summary_dir, exist_ok=True)
    return (
        build_default_output_path(base_save_dir, model_name, subject_label, result_stem),
        os.path.join(save_summary_dir, f"{file_prefix}_{time_str}_summary.txt"),
    )


def save_run_summary(subject_metrics, overall_metrics, output_path, args, progressive_summary=None):
    display_run_mode = "eval" if args.run_mode == "eval" else args.run_mode
    lines = [
        f"run_mode={display_run_mode}",
        f"selected_subjects={args.selected_subjects}",
        f"reasoning_effort={args.reasoning_effort}",
        f"max_tokens={args.max_tokens}",
        f"num_progressive_steps={args.num_progressive_steps}",
        f"enable_prefix_caching={args.enable_prefix_caching}",
        "",
        "------category level sta------",
    ]
    for subject, metrics in sorted(subject_metrics.items()):
        lines.append(format_subject_summary(subject, metrics))

    lines.extend(
        [
            "",
            "------overall sta------",
            f"questions={overall_metrics['question_count']}",
            f"accuracy={overall_metrics['accuracy']:.4f}",
            f"corr={overall_metrics['corr']}",
            f"wrong={overall_metrics['wrong']}",
            f"extraction_failed={overall_metrics['extraction_failed']}",
            f"avg_input_tokens={overall_metrics['avg_input_tokens']:.1f}",
            f"max_input_tokens={overall_metrics['max_input_tokens']}",
            f"avg_output_tokens={overall_metrics['avg_output_tokens']:.1f}",
            f"max_output_tokens={overall_metrics['max_output_tokens']}",
            f"time={overall_metrics['elapsed_seconds']:.2f}s",
            (
                f"qps={overall_metrics['questions_per_second']:.2f}"
                if overall_metrics["elapsed_seconds"] > 0
                else "qps=0.00"
            ),
        ]
    )

    if progressive_summary:
        lines.extend(["", "------progressive sta------"])
        for step_name, accuracy in progressive_summary["accuracy_by_step"].items():
            lines.append(
                f"{step_name}: acc={accuracy:.4f}, "
                f"corr={progressive_summary['num_correct_by_step'][step_name]}, "
                f"extraction_failed={progressive_summary['extraction_failed_by_step'][step_name]}"
            )

    with open(output_path, "w", encoding="utf-8") as fo:
        fo.write("\n".join(lines) + "\n")


def resolve_prepared_prefix_map(args):
    if args.run_mode == "eval":
        return None
    prepared_payload, prepared_prefix_map = load_prepared_prefix_map(args.prepared_prefixes_path)
    if args.source_model_label is None:
        args.source_model_label = (
            prepared_payload.get("source_model_label")
            or prepared_payload.get("source_tokenizer_name")
            or "source"
        )
    prepared_num_steps = prepared_payload.get("num_progressive_steps")
    if prepared_num_steps != args.num_progressive_steps:
        raise ValueError(
            f"Prepared prefixes were built with num_progressive_steps={prepared_num_steps}, "
            f"but the run requested {args.num_progressive_steps}."
        )
    print(
        f"Resolved prepared prefill config: source_model={args.source_model_label}, "
        f"prepared_prefixes_path={args.prepared_prefixes_path}"
    )
    return prepared_prefix_map


def build_runtime(args):
    encoding, stop_token_ids, system_message = build_gpt_oss_encoding(
        reasoning_effort=args.reasoning_effort
    )
    model = load_model(args, stop_token_ids)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    return model, tokenizer, encoding, system_message
