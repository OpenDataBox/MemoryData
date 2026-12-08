"""Dataset validation, canonicalization, and materialization for DB-Bench."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

from benchmark.lifelongagentbench.loader import load_db_bench_entries


VALID_OPERATIONS = {"SELECT", "INSERT", "UPDATE", "DELETE"}


def load_validated_entries(
    *,
    data_file: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    split_name: str = "train",
) -> dict[int, dict[str, Any]]:
    raw = load_db_bench_entries(
        data_file=data_file,
        dataset_dir=dataset_dir,
        split_name=split_name,
    )
    entries: dict[int, dict[str, Any]] = {}
    for raw_key, entry in raw.items():
        index = int(entry.get("sample_index", raw_key))
        if index in entries:
            raise ValueError(f"Duplicate DB-Bench sample_index: {index}")
        answer_info = entry.get("answer_info") or {}
        sql = str(answer_info.get("sql") or "").strip()
        if not sql:
            raise ValueError(f"Sample {index} has no ground-truth SQL")
        operation = sql.split(None, 1)[0].upper()
        if operation not in VALID_OPERATIONS:
            raise ValueError(f"Sample {index} has unsupported operation {operation}")
        if operation == "SELECT" and answer_info.get("direct") is None:
            raise ValueError(f"SELECT sample {index} has no direct answer")
        if operation != "SELECT" and answer_info.get("md5") is None:
            raise ValueError(f"DML sample {index} has no MD5 answer")
        table_info = entry.get("table_info") or {}
        if not table_info.get("name") or not table_info.get("column_info_list"):
            raise ValueError(f"Sample {index} has incomplete table metadata")
        entries[index] = entry
    ordered = dict(sorted(entries.items()))
    if list(ordered) != list(range(len(ordered))):
        raise ValueError("DB-Bench sample indices must be contiguous and start at zero")
    return ordered


def canonical_dataset_bytes(entries: Mapping[int, Mapping[str, Any]]) -> bytes:
    payload = {str(index): entries[index] for index in sorted(entries)}
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def dataset_sha256(entries: Mapping[int, Mapping[str, Any]]) -> str:
    return hashlib.sha256(canonical_dataset_bytes(entries)).hexdigest()


def materialize_official_json(
    entries: Mapping[int, Mapping[str, Any]], destination: Path
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {str(index): entries[index] for index in sorted(entries)}
    rendered = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if destination.exists() and destination.read_text(encoding="utf-8") == rendered:
        return
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(rendered, encoding="utf-8")
    os.replace(temporary, destination)


def select_prefix(entries: Mapping[int, Any], max_samples: int | None) -> list[int]:
    total = len(entries)
    if max_samples is None:
        count = total
    else:
        if max_samples < 1:
            raise ValueError("max_samples must be positive")
        count = min(max_samples, total)
    return list(range(count))
