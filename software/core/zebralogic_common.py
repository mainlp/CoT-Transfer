import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


REASONING_ROOT = Path(__file__).resolve().parents[2]
ZEBRALOGIC_EXPERIMENT_DIR = REASONING_ROOT / "experiments" / "zebralogic"
DEFAULT_PROMPT_PATH = ZEBRALOGIC_EXPERIMENT_DIR / "prompt_lib" / "original.txt"
DEFAULT_DATASET_NAME = "allenai/ZebraLogicBench"
DEFAULT_PRIVATE_DATASET_NAME = "allenai/ZebraLogicBench-private"
DEFAULT_DATASET_CONFIG = "grid_mode"


def get_default_prompt_path() -> str:
    return str(DEFAULT_PROMPT_PATH)


def _load_local_records(path: str) -> List[Dict[str, Any]]:
    dataset_path = Path(path).expanduser()
    if not dataset_path.is_absolute():
        dataset_path = REASONING_ROOT / dataset_path
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")

    if dataset_path.suffix == ".jsonl":
        with dataset_path.open("r", encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
    elif dataset_path.suffix == ".json":
        with dataset_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            records = payload
        elif isinstance(payload, dict):
            for key in ("records", "results", "data"):
                if isinstance(payload.get(key), list):
                    records = payload[key]
                    break
            else:
                raise ValueError(f"Unsupported JSON payload format: {dataset_path}")
        else:
            raise ValueError(f"Unsupported JSON payload format: {dataset_path}")
    else:
        raise ValueError(
            f"Unsupported dataset file extension for {dataset_path}. "
            "Expected .jsonl or .json."
        )
    return [dict(each) for each in records]


def load_zebra_logic(split: str, dataset_path: Optional[str] = None) -> List[Dict[str, Any]]:
    if dataset_path:
        return _load_local_records(dataset_path)

    from datasets import load_dataset

    dataset = load_dataset(DEFAULT_DATASET_NAME, DEFAULT_DATASET_CONFIG, split=split)
    return [dict(each) for each in dataset]


def load_private_solutions(
    split: str,
    dataset_path: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    if dataset_path:
        records = _load_local_records(dataset_path)
        result = {}
        for each in records:
            if "id" not in each:
                raise KeyError("Local private dataset row is missing 'id'.")
            if "solution" not in each:
                raise KeyError("Local private dataset row is missing 'solution'.")
            result[str(each["id"])] = dict(each["solution"])
        return result

    from datasets import load_dataset

    dataset = load_dataset(
        DEFAULT_PRIVATE_DATASET_NAME,
        DEFAULT_DATASET_CONFIG,
        split=split,
    )
    return {each["id"]: dict(each["solution"]) for each in dataset}


def build_scoring_method(reasoning_effort: Optional[str] = None) -> str:
    if reasoning_effort:
        return f"zebralogic-eval-gpt-oss-{reasoning_effort}-solution-only"
    return "zebralogic-eval-solution-only"


def build_args_path_parts(
    model_name: str,
    selected_sizes: str,
    reasoning_effort: Optional[str] = None,
) -> List[str]:
    sizes = selected_sizes.replace(",", "-").replace(" ", "_")
    return [
        model_name.split("/")[-1],
        build_scoring_method(reasoning_effort),
        sizes,
    ]


def select_by_size(records: Iterable[Dict[str, Any]], size: str) -> List[Dict[str, Any]]:
    return [each for each in records if each["size"] == size]


def _parse_grid_size(size: str) -> Optional[Tuple[int, int]]:
    match = re.fullmatch(r"\s*(\d+)\s*\*\s*(\d+)\s*", str(size))
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _size_bucket(size: str) -> Optional[str]:
    parsed = _parse_grid_size(size)
    if parsed is None:
        return None
    rows, cols = parsed
    compact = rows * 10 + cols

    if compact in {22, 23, 24, 25, 26, 32, 33, 42}:
        return "small"
    if compact in {34, 35, 36, 43, 44, 52, 62}:
        return "medium"
    if compact in {45, 46, 53, 54, 63}:
        return "large"
    return "x-large"


def resolve_selected_sizes(
    records: Sequence[Dict[str, Any]],
    selected_sizes: str,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    all_sizes = sorted({each["size"] for each in records})
    if selected_sizes == "all":
        chosen_sizes = all_sizes
    else:
        requested_tokens = [each.strip() for each in selected_sizes.split(",") if each.strip()]
        requested_sizes = set()
        for token in requested_tokens:
            normalized = token.lower()
            if normalized in {"small", "medium", "large", "x-large", "xlarge", "x_large", "xl"}:
                normalized_bucket = {
                    "xlarge": "x-large",
                    "x_large": "x-large",
                    "xl": "x-large",
                }.get(normalized, normalized)
                for size in all_sizes:
                    if _size_bucket(size) == normalized_bucket:
                        requested_sizes.add(size)
                continue
            requested_sizes.add(token)

        chosen_sizes = [size for size in all_sizes if size in requested_sizes]

    if not chosen_sizes:
        raise ValueError(
            f"No sizes selected from --selected_sizes={selected_sizes!r}. "
            f"Available sizes: {', '.join(all_sizes)}"
        )

    selected_records: List[Dict[str, Any]] = []
    for size in chosen_sizes:
        selected_records.extend(select_by_size(records, size))
    return chosen_sizes, selected_records


def build_solution_schema(example: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    columns = example["solution"]["header"]
    rows = example["solution"]["rows"]
    schema = {}
    for index in range(len(rows)):
        schema[f"House {index + 1}"] = {column: "___" for column in columns[1:]}
    return schema


def build_solution_table_from_solution(solution: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    columns = solution["header"]
    rows = solution["rows"]
    table = {}
    for index, row in enumerate(rows):
        table[f"House {index + 1}"] = {
            columns[column_index]: row[column_index]
            for column_index in range(1, len(columns))
        }
    return table


def build_solution_table(example: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return build_solution_table_from_solution(example["solution"])


def generate_prompt(curr: Dict[str, Any], prompt_path: Optional[str] = None) -> str:
    prompt = Path(prompt_path or DEFAULT_PROMPT_PATH).read_text(encoding="utf-8")
    prompt = prompt.replace(
        "{SCHEMA}",
        json.dumps(build_solution_schema(curr), ensure_ascii=False, indent=2),
    )
    return prompt.replace("{PUZZLE}", curr["puzzle"])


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


def extract_text_after_final_channel(text: str) -> Optional[str]:
    marker = "<|channel|>final<|message|>"
    if not text:
        return None
    index = text.rfind(marker)
    if index == -1:
        return None
    return text[index + len(marker) :].strip()


def strip_thinking_content(text: str) -> str:
    if not text:
        return ""

    closing_tags = list(re.finditer(r"</think\s*>", text, flags=re.IGNORECASE))
    if closing_tags:
        return text[closing_tags[-1].end() :].strip()
    return text.strip()


def extract_last_complete_json(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None

    stack = []
    last_json_start = None
    last_json_str = None

    for index, char in enumerate(text):
        if char == "{":
            stack.append(index)
            if last_json_start is None:
                last_json_start = index
        elif char == "}":
            if stack:
                stack.pop()
                if not stack:
                    last_json_str = text[last_json_start : index + 1]
                    last_json_start = None

    if not last_json_str:
        return None

    try:
        return json.loads(last_json_str.replace("\n", ""))
    except json.JSONDecodeError:
        return None


def iter_json_candidates(text: str):
    if not text:
        return

    for pattern in (
        r"```json\s*(\{.*?\})\s*```",
        r"```\s*(\{.*?\})\s*```",
    ):
        for match in re.finditer(pattern, text, flags=re.DOTALL | re.IGNORECASE):
            yield match.group(1)

    stack = []
    start = None
    for index, char in enumerate(text):
        if char == "{":
            if not stack:
                start = index
            stack.append(index)
        elif char == "}":
            if stack:
                stack.pop()
                if not stack and start is not None:
                    yield text[start : index + 1]
                    start = None


def try_load_json(candidate: str) -> Optional[Dict[str, Any]]:
    variants = [
        candidate.strip(),
        candidate.strip().replace("\n", " "),
        re.sub(r",\s*([}\]])", r"\1", candidate.strip()),
    ]
    seen = set()
    for variant in variants:
        if not variant or variant in seen:
            continue
        seen.add(variant)
        try:
            return json.loads(variant)
        except json.JSONDecodeError:
            continue
    return None


def normalize_cell(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, list):
        value = value[0] if value else None
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    value = value.strip()
    return value.lower() if value else None


def extract_prediction_table(
    text: Optional[str],
    *,
    strip_thinking: bool = False,
) -> Optional[Dict[str, Any]]:
    visible_text = strip_thinking_content(text) if strip_thinking else text
    candidates = []

    parsed = extract_last_complete_json(visible_text)
    if parsed is not None:
        candidates.append(parsed)

    for candidate in reversed(list(iter_json_candidates(visible_text))):
        parsed = try_load_json(candidate)
        if parsed is not None:
            candidates.append(parsed)

    for parsed in candidates:
        if isinstance(parsed, dict) and "solution" in parsed and isinstance(
            parsed["solution"], dict
        ):
            return parsed["solution"]
        if isinstance(parsed, dict):
            return parsed
    return None


def score_prediction(
    solution_table: Dict[str, Dict[str, Any]],
    prediction_table: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    total_cells = 0
    correct_cells = 0
    if not isinstance(prediction_table, dict):
        prediction_table = {}

    for house, columns in solution_table.items():
        predicted_house = prediction_table.get(house)
        for column, truth_value in columns.items():
            total_cells += 1
            if not isinstance(predicted_house, dict):
                continue
            if column not in predicted_house:
                continue
            predicted_value = normalize_cell(predicted_house[column])
            if predicted_value is None:
                continue
            if normalize_cell(truth_value) == predicted_value:
                correct_cells += 1

    return {
        "correct_cells": correct_cells,
        "total_cells": total_cells,
        "solved": correct_cells == total_cells,
    }


def build_summary(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total_puzzles = len(records)
    solved_puzzles = sum(1 for each in records if each["solved"])
    total_cells = sum(each["total_cells"] for each in records)
    correct_cells = sum(each["correct_cells"] for each in records)
    parse_failed = sum(1 for each in records if each["parse_failed"])

    return {
        "puzzle_acc": solved_puzzles / total_puzzles if total_puzzles else 0.0,
        "cell_acc": correct_cells / total_cells if total_cells else 0.0,
        "solved_puzzles": solved_puzzles,
        "total_puzzles": total_puzzles,
        "correct_cells": correct_cells,
        "total_cells": total_cells,
        "parse_failed": parse_failed,
        "parse_failed_rate": parse_failed / total_puzzles if total_puzzles else 0.0,
    }


def aggregate_metrics(
    records: Sequence[Dict[str, Any]],
    elapsed_seconds: float,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    size_metrics = {}
    grouped_records = defaultdict(list)
    for each in records:
        grouped_records[each["size"]].append(each)

    total_questions = len(records)
    for size, size_records in sorted(grouped_records.items()):
        summary = build_summary(size_records)
        question_count = len(size_records)
        size_elapsed_seconds = (
            elapsed_seconds * question_count / total_questions if total_questions else 0.0
        )
        size_metrics[size] = {
            "puzzle_acc": summary["puzzle_acc"],
            "cell_acc": summary["cell_acc"],
            "solved_puzzles": summary["solved_puzzles"],
            "total_puzzles": summary["total_puzzles"],
            "parse_failed": summary["parse_failed"],
            "avg_input_tokens": sum(
                each["input_tokens"] for each in size_records
            ) / max(question_count, 1),
            "max_input_tokens": max(
                (each["input_tokens"] for each in size_records),
                default=0,
            ),
            "avg_output_tokens": sum(
                each["output_tokens"] for each in size_records
            ) / max(question_count, 1),
            "max_output_tokens": max(
                (each["output_tokens"] for each in size_records),
                default=0,
            ),
            "elapsed_seconds": size_elapsed_seconds,
            "questions_per_second": (
                question_count / size_elapsed_seconds if size_elapsed_seconds > 0 else 0.0
            ),
        }

    overall_summary = build_summary(records)
    overall_metrics = {
        "puzzle_acc": overall_summary["puzzle_acc"],
        "cell_acc": overall_summary["cell_acc"],
        "solved_puzzles": overall_summary["solved_puzzles"],
        "total_puzzles": overall_summary["total_puzzles"],
        "parse_failed": overall_summary["parse_failed"],
        "avg_input_tokens": sum(each["input_tokens"] for each in records) / max(total_questions, 1),
        "max_input_tokens": max((each["input_tokens"] for each in records), default=0),
        "avg_output_tokens": sum(each["output_tokens"] for each in records) / max(total_questions, 1),
        "max_output_tokens": max((each["output_tokens"] for each in records), default=0),
        "elapsed_seconds": elapsed_seconds,
        "questions_per_second": total_questions / elapsed_seconds if elapsed_seconds > 0 else 0.0,
    }
    return size_metrics, overall_metrics


def save_res(
    records: Sequence[Dict[str, Any]],
    output_path: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload = dict(metadata or {})
    payload["summary"] = build_summary(records)
    payload["records"] = list(records)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return payload["summary"]


def format_size_summary(size: str, metrics: Dict[str, Any]) -> str:
    return (
        f"{size}: puzzles={metrics['total_puzzles']}, "
        f"puzzle_acc={metrics['puzzle_acc']:.4f}, "
        f"cell_acc={metrics['cell_acc']:.4f}, "
        f"parse_failed={metrics['parse_failed']}, "
        f"avg_input_tokens={metrics['avg_input_tokens']:.1f}, "
        f"max_input_tokens={metrics['max_input_tokens']}, "
        f"avg_output_tokens={metrics['avg_output_tokens']:.1f}, "
        f"max_output_tokens={metrics['max_output_tokens']}, "
        f"time={metrics['elapsed_seconds']:.2f}s, "
        f"qps={metrics['questions_per_second']:.2f}"
    )


def build_empty_size_metrics() -> Dict[str, Any]:
    return {
        "puzzle_acc": 0.0,
        "cell_acc": 0.0,
        "solved_puzzles": 0,
        "total_puzzles": 0,
        "parse_failed": 0,
        "avg_input_tokens": 0.0,
        "max_input_tokens": 0,
        "avg_output_tokens": 0.0,
        "max_output_tokens": 0,
        "elapsed_seconds": 0.0,
        "questions_per_second": 0.0,
    }


def save_run_summary(
    size_metrics: Dict[str, Dict[str, Any]],
    overall_metrics: Dict[str, Any],
    output_path: str,
    header_lines: Optional[Sequence[str]] = None,
) -> None:
    lines = list(header_lines or [])
    lines.append("------size level sta------")
    for size, metrics in sorted(size_metrics.items()):
        lines.append(format_size_summary(size, metrics))

    lines.extend(
        [
            "",
            "------overall sta------",
            f"puzzles={overall_metrics['total_puzzles']}",
            f"puzzle_acc={overall_metrics['puzzle_acc']:.4f}",
            f"cell_acc={overall_metrics['cell_acc']:.4f}",
            f"solved_puzzles={overall_metrics['solved_puzzles']}",
            f"parse_failed={overall_metrics['parse_failed']}",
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

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
