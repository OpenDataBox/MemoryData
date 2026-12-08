"""Utilities for loading and normalizing LifelongAgentBench datasets."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

try:
    import pyarrow as pa
    import pyarrow.ipc as ipc
except ImportError:  # pragma: no cover - optional dependency
    pa = None
    ipc = None


def get_lifelong_dataset_root() -> Path:
    """Return the default local LifelongAgentBench dataset root."""
    return Path(__file__).resolve().parents[2] / "datasets" / "LifelongAgentBench" / "datasets"


def resolve_db_bench_dataset_path(dataset_dir: str | Path | None = None) -> Path:
    """Return the local db_bench dataset directory."""
    if dataset_dir is not None:
        return Path(dataset_dir)
    return get_lifelong_dataset_root() / "db_bench"


def load_db_bench_entries(
    *,
    data_file: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    split_name: str = "train",
    use_hf: bool = False,
) -> dict[str, dict[str, Any]]:
    """Load db_bench entries from processed JSON, local save_to_disk, or HuggingFace."""
    if use_hf:
        rows = _load_db_bench_rows_from_hf(split_name)
        return _normalize_db_bench_entries(rows)

    if data_file is not None:
        data_path = Path(data_file)
        if not data_path.exists():
            rows = _load_db_bench_rows_from_hf(split_name)
            return _normalize_db_bench_entries(rows)
        with open(data_path, encoding="utf-8") as file:
            payload = json.load(file)
        return _normalize_db_bench_entries(payload)

    dataset_path = resolve_db_bench_dataset_path(dataset_dir)
    if not dataset_path.exists():
        rows = _load_db_bench_rows_from_hf(split_name)
        return _normalize_db_bench_entries(rows)
    rows = _load_rows_from_dataset_dir(dataset_path, split_name)
    return _normalize_db_bench_entries(rows)


def format_db_bench_context(entry: dict[str, Any]) -> str:
    """Format a debug-only context that exposes rows.

    Do not use this helper for formal DB-Bench runs: the official interactive
    protocol gives the agent the table name and headers, then exposes rows only
    through SQL observations.
    """
    table_info = entry.get("table_info") or {}
    table_name = str(table_info.get("name") or "unknown_table")
    column_info_list = table_info.get("column_info_list") or []
    row_list = table_info.get("row_list") or []

    lines = [f"Table: {table_name}", "Columns:"]
    for column in column_info_list:
        if isinstance(column, dict):
            column_name = str(column.get("name") or "unknown_column")
            column_type = str(column.get("type") or "UNKNOWN")
            lines.append(f"- {column_name}: {column_type}")
        else:
            lines.append(f"- {column}")

    lines.append("Rows:")
    for row in row_list:
        lines.append(f"- {row}")

    return "\n".join(lines).strip()


def _load_db_bench_rows_from_hf(split_name: str) -> list[dict[str, Any]]:
    """Load db_bench rows from HuggingFace when datasets is available."""
    from benchmark.memoryagentbench.hf_datasets import load_dataset

    raw_dataset = load_dataset(
        "csyq/LifelongAgentBench",
        data_dir="db_bench",
        split=split_name,
    )
    return list(raw_dataset)


def _load_rows_from_dataset_dir(dataset_path: Path, split_name: str) -> list[dict[str, Any]]:
    """Load rows from a local HuggingFace save_to_disk dataset directory."""
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"db_bench dataset path not found: {dataset_path}")

    try:
        from benchmark.memoryagentbench.hf_datasets import load_from_disk

        loaded_dataset = load_from_disk(str(dataset_path))
        if hasattr(loaded_dataset, "keys"):
            if split_name not in loaded_dataset:
                raise ValueError(
                    f"Split '{split_name}' not found at {dataset_path}. "
                    f"Available splits: {list(loaded_dataset.keys())}"
                )
            return list(loaded_dataset[split_name])
        return list(loaded_dataset)
    except Exception:
        return _load_rows_via_pyarrow(dataset_path, split_name)


def _load_rows_via_pyarrow(dataset_path: Path, split_name: str) -> list[dict[str, Any]]:
    """Load save_to_disk Arrow streams without relying on the datasets package."""
    if pa is None or ipc is None:
        raise ImportError(
            "pyarrow is required to load raw db_bench Arrow files when datasets is unavailable."
        )

    split_dir = dataset_path / split_name
    state_path = split_dir / "state.json"
    if not state_path.exists():
        raise FileNotFoundError(f"db_bench split state file not found: {state_path}")

    with open(state_path, "r", encoding="utf-8") as file:
        state = json.load(file)

    data_files = state.get("_data_files") or []
    rows: list[dict[str, Any]] = []
    for data_file in data_files:
        filename = data_file.get("filename")
        if not filename:
            continue
        arrow_path = split_dir / filename
        with pa.memory_map(str(arrow_path), "r") as source:
            table = ipc.open_stream(source).read_all()
        rows.extend(table.to_pylist())

    return rows


def _normalize_db_bench_entries(payload: Any) -> dict[str, dict[str, Any]]:
    """Normalize db_bench payloads into a sample_id -> entry mapping."""
    if isinstance(payload, dict):
        iterable = payload.items()
    elif isinstance(payload, list):
        iterable = [
            (str(row.get("sample_index", index)), row)
            for index, row in enumerate(payload)
        ]
    else:
        raise ValueError(f"Unsupported db_bench payload type: {type(payload).__name__}")

    normalized_entries: dict[str, dict[str, Any]] = {}
    for fallback_sample_id, row in iterable:
        normalized_entry = normalize_db_bench_entry(row, fallback_sample_id=fallback_sample_id)
        sample_id = str(normalized_entry.get("sample_index", fallback_sample_id))
        normalized_entries[sample_id] = normalized_entry

    return normalized_entries


def normalize_db_bench_entry(
    row: dict[str, Any],
    *,
    fallback_sample_id: str | None = None,
) -> dict[str, Any]:
    """Normalize one raw db_bench row into structured Python objects."""
    sample_index = _coerce_optional_int(row.get("sample_index"))
    if sample_index is None and fallback_sample_id is not None:
        sample_index = _coerce_optional_int(fallback_sample_id)

    answer_info = _parse_literal(row.get("answer_info"), default={})
    if not isinstance(answer_info, dict):
        answer_info = {}

    table_info = _parse_literal(row.get("table_info"), default={})
    if not isinstance(table_info, dict):
        table_info = {}

    skill_list = _parse_literal(row.get("skill_list"), default=[])
    if isinstance(skill_list, str):
        skill_list = [skill_list]
    elif not isinstance(skill_list, list):
        skill_list = list(skill_list) if skill_list else []

    column_info_list = table_info.get("column_info_list") or []
    if not isinstance(column_info_list, list):
        column_info_list = []
    row_list = table_info.get("row_list") or []
    if not isinstance(row_list, list):
        row_list = []

    table_info = {
        **table_info,
        "name": str(table_info.get("name") or ""),
        "column_info_list": column_info_list,
        "row_list": row_list,
    }

    answer_info = {
        **answer_info,
        "direct": answer_info.get("direct"),
        "md5": answer_info.get("md5"),
        "sql": answer_info.get("sql"),
    }

    return {
        "sample_index": sample_index,
        "instruction": str(row.get("instruction") or ""),
        "answer_info": answer_info,
        "table_info": table_info,
        "skill_list": [
            str(skill).strip()
            for skill in skill_list
            if str(skill).strip()
        ],
        "sql_instruction_row_list_entry_hash": _coerce_optional_int(
            row.get("sql_instruction_row_list_entry_hash")
        ),
    }


def _parse_literal(value: Any, *, default: Any) -> Any:
    """Parse JSON/Python-literal strings into structured values."""
    if value is None:
        return default
    if isinstance(value, (dict, list, tuple, int, float, bool)):
        return value

    text = str(value).strip()
    if not text:
        return default

    for parser in (ast.literal_eval, json.loads):
        try:
            return parser(text)
        except Exception:
            continue

    return default


def _coerce_optional_int(value: Any) -> int | None:
    """Convert a value to int when possible."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
