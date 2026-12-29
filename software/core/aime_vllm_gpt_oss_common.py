import json
import re
from typing import Any, Dict, Optional, Tuple

from software.core.aime_vllm_common import normalize_aime_answer


GPT_OSS_ANALYSIS_MARKER = "<|channel|>analysis<|message|>"
GPT_OSS_FINAL_MARKER = "<|channel|>final<|message|>"
GPT_OSS_FINAL_BRIDGE_MARKER = "<|end|><|start|>assistant<|channel|>final<|message|>"
GPT_OSS_RETURN_MARKER = "<|return|>"
GPT_OSS_FORCED_ANSWER_PREFIX = (
    "Based on the reasoning so far, the final answer is: \\boxed{"
)


def extract_gpt_oss_analysis_prefix(source_text: str) -> Tuple[str, bool]:
    if not source_text:
        return "", False

    text = source_text
    if GPT_OSS_ANALYSIS_MARKER in text:
        text = text.split(GPT_OSS_ANALYSIS_MARKER, 1)[1]

    if GPT_OSS_FINAL_BRIDGE_MARKER in text:
        return text.split(GPT_OSS_FINAL_BRIDGE_MARKER, 1)[0].strip(), True
    if GPT_OSS_FINAL_MARKER in text:
        return text.split(GPT_OSS_FINAL_MARKER, 1)[0].strip(), True
    if GPT_OSS_RETURN_MARKER in text:
        return text.split(GPT_OSS_RETURN_MARKER, 1)[0].strip(), True

    return text.strip(), False


def load_gpt_oss_solution_map_from_results(path: str, source_field: Optional[str]) -> Dict[int, str]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    results = data.get("results", [])
    solution_map: Dict[int, str] = {}
    complete_count = 0
    incomplete_count = 0
    missing_problem_idx_count = 0
    missing_source_field_count = 0

    for item in results:
        problem_idx = item.get("problem_idx")
        if problem_idx is None:
            missing_problem_idx_count += 1
            continue

        if source_field:
            source_text = item.get(source_field)
            if source_text is None:
                source_text = ""
                missing_source_field_count += 1
        else:
            source_text = (
                item.get("output")
                or item.get("raw_content")
                or item.get("output_text")
                or ""
            )
            if not source_text:
                missing_source_field_count += 1

        solution_text, reasoning_complete = extract_gpt_oss_analysis_prefix(source_text)
        solution_map[int(problem_idx)] = solution_text

        if reasoning_complete:
            complete_count += 1
        else:
            incomplete_count += 1

    source_label = source_field or "output|raw_content|output_text"
    print(
        f"Loaded GPT-OSS solutions from {path} field {source_label}: "
        f"{len(solution_map)} items "
        f"(complete={complete_count}, incomplete={incomplete_count}, "
        f"missing_problem_idx={missing_problem_idx_count}, "
        f"missing_source_field={missing_source_field_count})"
    )
    return solution_map


def build_gpt_oss_forced_suffix(
    partial_analysis: str,
    force_analysis: bool,
    force_answer: bool,
) -> str:
    partial_analysis = (partial_analysis or "").strip()
    suffix = ""

    if force_analysis:
        suffix += GPT_OSS_ANALYSIS_MARKER
        if partial_analysis:
            suffix += partial_analysis

    if force_answer:
        suffix += GPT_OSS_FINAL_BRIDGE_MARKER + GPT_OSS_FORCED_ANSWER_PREFIX

    return suffix


def build_gpt_oss_analysis_suffix(partial_analysis: str) -> str:
    partial_analysis = (partial_analysis or "").strip()
    if not partial_analysis:
        return GPT_OSS_ANALYSIS_MARKER
    return GPT_OSS_ANALYSIS_MARKER + partial_analysis


def validate_gpt_oss_reasoning_input(
    prompt_text: str,
    run_mode: str,
    *,
    require_forced_answer_prefix: Optional[str] = None,
) -> None:
    analysis_index = prompt_text.rfind(GPT_OSS_ANALYSIS_MARKER)
    bridge_index = prompt_text.rfind(GPT_OSS_FINAL_BRIDGE_MARKER)
    final_index = prompt_text.rfind(GPT_OSS_FINAL_MARKER)
    return_index = prompt_text.rfind(GPT_OSS_RETURN_MARKER)

    if run_mode == "continue":
        if analysis_index == -1:
            raise ValueError(
                "Continue mode requires the model input to contain a GPT-OSS analysis channel."
            )
        if bridge_index != -1 or final_index != -1 or return_index != -1:
            raise ValueError(
                "Continue mode requires an open GPT-OSS reasoning prefix only; found a reasoning terminator."
            )
        return

    if run_mode == "force_answer":
        if analysis_index == -1:
            raise ValueError(
                "Force-answer mode requires the model input to contain a GPT-OSS analysis channel."
            )
        if bridge_index == -1:
            raise ValueError(
                "Force-answer mode requires the model input to contain a GPT-OSS final bridge marker."
            )
        if bridge_index < analysis_index:
            raise ValueError(
                "Force-answer mode requires the GPT-OSS final bridge marker to appear after analysis."
            )
        if require_forced_answer_prefix and require_forced_answer_prefix not in prompt_text[bridge_index:]:
            raise ValueError(
                "Force-answer mode requires the forced-answer prefix after the GPT-OSS final bridge marker."
            )


def extract_gpt_oss_forced_answer(text: str) -> Optional[str]:
    if not text:
        return None

    match = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*\}?", text.strip())
    if not match:
        return None
    return normalize_aime_answer(match.group(1))


def extract_text_after_gpt_oss_final_channel(text: str) -> str:
    if not text:
        return ""
    index = text.rfind(GPT_OSS_FINAL_MARKER)
    if index == -1:
        return ""
    return text[index + len(GPT_OSS_FINAL_MARKER) :].strip()


def build_gpt_oss_encoding(reasoning_effort: str) -> tuple[Any, list[int], Any]:
    from openai_harmony import (
        HarmonyEncodingName,
        ReasoningEffort,
        SystemContent,
        load_harmony_encoding,
    )

    encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
    stop_token_ids = encoding.stop_tokens_for_assistant_actions()
    reasoning_effort_map = {
        "low": ReasoningEffort.LOW,
        "medium": ReasoningEffort.MEDIUM,
        "high": ReasoningEffort.HIGH,
    }
    system_message = SystemContent.new().with_reasoning_effort(
        reasoning_effort_map[reasoning_effort]
    )
    return encoding, stop_token_ids, system_message


def build_gpt_oss_prefill_ids(
    encoding: Any,
    system_message: Any,
    prompt_text: str,
) -> list[int]:
    from openai_harmony import Conversation, Message, Role

    conversation = Conversation.from_messages(
        [
            Message.from_role_and_content(Role.SYSTEM, system_message),
            Message.from_role_and_content(Role.USER, prompt_text),
        ]
    )
    return encoding.render_conversation_for_completion(conversation, Role.ASSISTANT)
