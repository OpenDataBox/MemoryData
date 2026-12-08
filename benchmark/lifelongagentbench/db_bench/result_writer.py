"""Crash-resistant DB-Bench result persistence."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping


class ResultWriter:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.predictions_path = output_dir / "predictions.jsonl"
        self.errors_path = output_dir / "errors.jsonl"
        self.summary_path = output_dir / "summary.json"
        self.manifest_path = output_dir / "run_manifest.json"

    def initialize(self) -> None:
        """Create run artifacts only after the caller finishes safety checks."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.errors_path.touch(exist_ok=True)

    def records(self) -> list[dict[str, Any]]:
        if not self.predictions_path.exists():
            return []
        records: list[dict[str, Any]] = []
        seen: set[int] = set()
        for line_number, line in enumerate(
            self.predictions_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            record = json.loads(line)
            index = int(record["sample_index"])
            if index in seen:
                raise RuntimeError(
                    f"Duplicate sample_index {index} at line {line_number}"
                )
            seen.add(index)
            records.append(record)
        return sorted(records, key=lambda item: int(item["sample_index"]))

    def validate_contiguous_prefix(self, total_expected: int) -> None:
        indices = [int(record["sample_index"]) for record in self.records()]
        if indices != list(range(len(indices))):
            raise RuntimeError(
                "Resume data is not a contiguous prefix starting at sample 0: "
                f"{indices[:10]}"
            )
        if len(indices) > total_expected:
            raise RuntimeError("Resume data contains more samples than this run")

    def write_or_validate_manifest(self, manifest: Mapping[str, Any]) -> None:
        payload = dict(manifest)
        if self.manifest_path.exists():
            current = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if current != payload:
                raise RuntimeError(
                    "Run manifest differs from existing output; refusing unsafe resume"
                )
            return
        self._atomic_text(
            self.manifest_path,
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        )

    def upsert_prediction(self, record: Mapping[str, Any]) -> None:
        index = int(record["sample_index"])
        current = self.records()
        positions = {
            int(existing["sample_index"]): position
            for position, existing in enumerate(current)
        }
        if index not in positions:
            if index != len(current):
                raise RuntimeError(
                    f"Refusing non-contiguous append of sample {index}; next={len(current)}"
                )
            self._append_jsonl(self.predictions_path, record)
            return
        position = positions[index]
        if current[position].get("run_status") == "completed":
            raise RuntimeError(f"Refusing to replace completed sample {index}")
        current[position] = dict(record)
        self._atomic_jsonl(self.predictions_path, current)

    def append_error(self, record: Mapping[str, Any]) -> None:
        self._append_jsonl(self.errors_path, record)

    def write_summary(self, summary: Mapping[str, Any]) -> None:
        self._atomic_text(
            self.summary_path,
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        )

    @staticmethod
    def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    @classmethod
    def _atomic_jsonl(cls, path: Path, records: Iterable[Mapping[str, Any]]) -> None:
        cls._atomic_text(
            path,
            "".join(
                json.dumps(record, ensure_ascii=False) + "\n" for record in records
            ),
        )

    @staticmethod
    def _atomic_text(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
