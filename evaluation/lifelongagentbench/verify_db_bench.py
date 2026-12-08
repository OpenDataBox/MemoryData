"""Independently recompute a DB-Bench summary from predictions.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.lifelongagentbench.db_bench.result_writer import ResultWriter
from evaluation.lifelongagentbench.eval_db_bench import (
    aggregate_summary,
)


DERIVED_KEYS = {
    "total",
    "attempted",
    "completed",
    "failed",
    "exact_match_count",
    "exact_match_rate",
    "task_success_count",
    "task_success_rate",
    "format_valid_count",
    "format_valid_rate",
    "api_call_count",
    "input_tokens",
    "output_tokens",
    "total_latency_seconds",
    "denominator_policy",
    "em_definition",
    "by_operation_type",
}


def verify(output_dir: Path) -> dict[str, object]:
    writer = ResultWriter(output_dir)
    records = writer.records()
    stored = json.loads(writer.summary_path.read_text(encoding="utf-8"))
    metadata = {key: value for key, value in stored.items() if key not in DERIVED_KEYS}
    recomputed = aggregate_summary(
        records,
        total_expected=int(stored["total"]),
        metadata=metadata,
    )
    compared_keys = sorted(set(stored) | set(recomputed))
    mismatches = {
        key: {"stored": stored.get(key), "recomputed": recomputed.get(key)}
        for key in compared_keys
        if stored.get(key) != recomputed.get(key)
    }
    indices = [int(record["sample_index"]) for record in records]
    contiguous = indices == list(range(len(indices)))
    coverage_complete = len(records) == int(stored["total"])
    failed_without_error = [
        int(record["sample_index"])
        for record in records
        if record.get("run_status") == "failed" and not record.get("finish_reason")
    ]
    return {
        "prediction_count": len(records),
        "expected_total": int(stored["total"]),
        "contiguous_prefix": contiguous,
        "coverage_complete": coverage_complete,
        "failed_records_without_error": failed_without_error,
        "summary_mismatches": mismatches,
        "valid": contiguous
        and coverage_complete
        and not failed_without_error
        and not mismatches,
        "recomputed_summary": recomputed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--write-verified", action="store_true")
    args = parser.parse_args()
    output_dir = Path(args.output_dir).resolve()
    report = verify(output_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.write_verified:
        (output_dir / "summary_verified.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
