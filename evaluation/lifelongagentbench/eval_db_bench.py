#!/usr/bin/env python3
"""eval_db_bench.py

Standalone diagnostic script for DB-Bench artifacts and dataset plumbing.

Metrics:
  - overall accuracy: fraction of samples answered correctly
  - per-skill accuracy: accuracy broken down by SQL skill
  - skill list: select, insert, delete, update, where_*, order_by_*, group_by_*,
                having_*, limit_*, subquery_*, column_alias, table_alias

Diagnostic logic:
  - SELECT queries: agent's answer must match the ground truth rows (DirectTypeAnswerValidator)
  - INSERT/DELETE/UPDATE queries: ``pred_answer`` must already be the observed MD5
    of the post-execution table state; this script does not execute predicted SQL

This script cannot reproduce official DML task success from raw model SQL without
the MySQL task environment. ``--use_gt`` is only a dataset/parser sanity check and
therefore treats ground-truth DML rows as valid by construction. For authoritative
end-to-end evaluation, use MemoryData's unified ``main.py`` entry point. To verify
a completed interactive run without rerunning MySQL, use
``evaluation.lifelongagentbench.verify_db_bench``; it recomputes the summary from
the official outcomes already stored in ``predictions.jsonl``.

Usage examples
--------------
# Evaluate from a JSONL predictions file:
    python eval_db_bench.py --preds results/db_bench_preds.jsonl \
        --data_file data/v0303/db_bench/processed/v0317_first500/entry_dict.json

# Quick sanity check with ground-truth answers:
    python eval_db_bench.py --use_gt \
        --data_file data/v0303/db_bench/processed/v0317_first500/entry_dict.json

# Evaluate directly from the local save_to_disk dataset:
    python eval_db_bench.py --use_gt \
        --data_dir datasets/LifelongAgentBench/datasets/db_bench

# Evaluate using the HuggingFace parquet dataset:
    python eval_db_bench.py --use_gt --use_hf

Predictions JSONL format (one JSON per line):
    {"sample_id": "0", "pred_answer": "(42, 'Alice')"}

For DML samples, ``pred_answer`` must be a table-state MD5 produced by an
external execution pipeline, not SQL text.

If --use_hf is set, loads from csyq/LifelongAgentBench on HuggingFace.
Set HF_ENDPOINT=https://hf-mirror.com for mirror access.

For full pipeline evaluation with a language model, connect OpenAI API:
    export OPENAI_API_KEY='<your-api-key>'
    export OPENAI_BASE_URL=https://api.openai.com/v1
    python main.py --agent_config config/reference_simple_rag_bm25.yaml \
        --dataset_config benchmark/lifelongagentbench/db_bench/config/DBBench.yaml
"""

import re
import sys
import json
import math
import argparse
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.lifelongagentbench.loader import (
    load_db_bench_entries,
    resolve_db_bench_dataset_path,
)

DB_BENCH_SKILLS = sorted([
    "select", "insert", "delete", "update",
    "where_single_condition", "where_multiple_conditions",
    "order_by_single_column", "limit_only",
    "column_alias", "table_alias",
    "where_nested_conditions",
    "group_by_single_column", "group_by_multiple_columns",
    "having_single_condition_with_aggregate",
    "having_multiple_conditions_with_aggregate",
    "having_aggregate_calculation",
    "order_by_multiple_columns_same_direction",
    "order_by_multiple_columns_different_directions",
    "limit_and_offset",
    "subquery_single", "subquery_multiple", "subquery_nested",
])


EM_DEFINITION = (
    "First valid Operation parsed by LifelongAgentBench "
    "DBBench._parse_agent_response; strict case-sensitive equality after "
    "the parser's strip and newline-to-space normalization."
)


def parser_normalize_sql(sql: str) -> str:
    return sql.strip().replace("\n", " ")


def sql_exact_match(predicted_sql_list: list[str], gold_sql: str) -> bool:
    """Return the strict SQL diagnostic without replacing official task success."""
    return bool(predicted_sql_list) and (
        predicted_sql_list[0] == parser_normalize_sql(gold_sql)
    )


def aggregate_summary(
    records: Iterable[Mapping[str, object]],
    *,
    total_expected: int,
    metadata: Mapping[str, object],
) -> dict[str, object]:
    """Aggregate interactive-run diagnostics with all selected rows as denominator."""
    rows = list(records)
    denominator = int(total_expected)
    grouped: dict[str, dict[str, int | float]] = defaultdict(
        lambda: {
            "total": 0,
            "attempted": 0,
            "exact_match_count": 0,
            "task_success_count": 0,
            "format_valid_count": 0,
        }
    )
    for row in rows:
        group = grouped[str(row.get("operation_type") or "UNKNOWN")]
        group["attempted"] = int(group["attempted"]) + 1
        group["exact_match_count"] = int(group["exact_match_count"]) + int(
            bool(row.get("sql_exact_match"))
        )
        group["task_success_count"] = int(group["task_success_count"]) + int(
            bool(row.get("task_success"))
        )
        group["format_valid_count"] = int(group["format_valid_count"]) + int(
            bool(row.get("format_valid"))
        )
    operation_totals = metadata.get("operation_totals", {})
    if isinstance(operation_totals, Mapping):
        for operation, total in operation_totals.items():
            grouped[str(operation)]["total"] = int(total)
    for group in grouped.values():
        total = int(group["total"])
        for count_key, rate_key in (
            ("exact_match_count", "exact_match_rate"),
            ("task_success_count", "task_success_rate"),
            ("format_valid_count", "format_valid_rate"),
        ):
            group[rate_key] = int(group[count_key]) / total if total else 0.0

    summary: dict[str, object] = {
        "total": denominator,
        "attempted": len(rows),
        "completed": sum(row.get("run_status") == "completed" for row in rows),
        "failed": sum(row.get("run_status") == "failed" for row in rows),
        "exact_match_count": sum(bool(row.get("sql_exact_match")) for row in rows),
        "task_success_count": sum(bool(row.get("task_success")) for row in rows),
        "format_valid_count": sum(bool(row.get("format_valid")) for row in rows),
        "api_call_count": sum(int(row.get("api_call_count") or 0) for row in rows),
        "input_tokens": sum(int(row.get("input_tokens") or 0) for row in rows),
        "output_tokens": sum(int(row.get("output_tokens") or 0) for row in rows),
        "total_latency_seconds": sum(
            float(row.get("latency_seconds") or 0.0) for row in rows
        ),
        "denominator_policy": (
            "Rates divide by every selected sample; failed and missing samples are zero."
        ),
        "em_definition": EM_DEFINITION,
        "by_operation_type": dict(sorted(grouped.items())),
    }
    for count_key in (
        "exact_match_count",
        "task_success_count",
        "format_valid_count",
    ):
        summary[count_key.replace("_count", "_rate")] = (
            int(summary[count_key]) / denominator if denominator else 0.0
        )
    summary.update(metadata)
    return summary


# ---------------------------------------------------------------------------
# DirectTypeAnswerValidator (mirrors task.py)
# ---------------------------------------------------------------------------

class DirectTypeAnswerValidator:
    @staticmethod
    def _is_two_float_equal(f1: float, f2: float) -> bool:
        return math.isclose(f1, f2, rel_tol=1e-06, abs_tol=1e-06)

    @staticmethod
    def _get_tuple_position_list(answer: str) -> Optional[list[tuple[int, int]]]:
        result = []
        start = None
        disable = False
        disable_word = "Decimal"
        for i, ch in enumerate(answer):
            if ch == "(":
                if disable_word == answer[i - len(disable_word):i]:
                    if disable: return None
                    disable = True
                    continue
                start = i
            elif ch == ")":
                if disable:
                    disable = False
                    continue
                if start is None: return None
                result.append((start, i))
                start = None
        if start is not None: return None
        return result

    @staticmethod
    def _validate_single_tuple(agent_str: str, gt_tuple: tuple) -> bool:
        parts = [p.strip() for p in re.split(r"\s*,\s*", agent_str) if p.strip()]
        if len(parts) != len(gt_tuple): return False
        for ap, gp in zip(parts, gt_tuple):
            if isinstance(gp, (int, float)):
                ap = re.sub(r'^Decimal\((["\']?)(.*?)(["\']?)\)$', r"\2", ap)
                valid = "0123456789.-"
                s, e = 0, len(ap)
                for i in range(len(ap)):
                    if ap[i] in valid: break
                    s = i
                for i in range(len(ap)-1, -1, -1):
                    if ap[i] in valid: break
                    e = i + 1
                try:
                    if not DirectTypeAnswerValidator._is_two_float_equal(float(ap[s:e]), float(gp)): return False
                except: return False
            elif isinstance(gp, str):
                if 0 < len(ap) - len(gp) <= 2:
                    head_strip_flag = False
                    tail_strip_flag = False
                    for q in ["'", '"']:
                        if (
                            ap.startswith(q)
                            and not gp.startswith(q)
                            and not head_strip_flag
                        ):
                            ap = ap[1:]
                            head_strip_flag = True
                        if (
                            ap.endswith(q)
                            and not gp.endswith(q)
                            and not tail_strip_flag
                        ):
                            ap = ap[:-1]
                            tail_strip_flag = True
                    if ap != gp:
                        return False
                if ap != gp: return False
            else:
                return False
        return True

    @staticmethod
    def validate(agent_answer: str, ground_truth: list) -> bool:
        tpl = DirectTypeAnswerValidator._get_tuple_position_list(agent_answer)
        if tpl is None: return False
        gt = [tuple(r) for r in ground_truth]
        if len(tpl) == 0:
            if len(gt) == 0: return True
            if len(gt) != 1: return False
            return DirectTypeAnswerValidator._validate_single_tuple(agent_answer, gt[0])
        if len(tpl) != len(gt): return False
        for (s, e), gt_row in zip(tpl, gt):
            if not DirectTypeAnswerValidator._validate_single_tuple(agent_answer[s+1:e], gt_row): return False
        return True


def format_direct_answer_rows(ground_truth_rows: Sequence[Sequence[object]]) -> str:
    """Serialize direct-answer rows into the tuple format expected by the validator."""
    formatted_rows = []
    for row in ground_truth_rows or []:
        if not isinstance(row, (list, tuple)):
            row = [row]
        formatted_rows.append("(" + ", ".join(repr(item) for item in row) + ")")
    return "\n".join(formatted_rows)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_from_json(data_file_path: str) -> dict:
    """Load processed entry_dict.json from project data directory."""
    return load_db_bench_entries(data_file=data_file_path)


def load_from_hf(split: str = "train") -> dict:
    """Load from HuggingFace csyq/LifelongAgentBench / db_bench."""
    import os

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    print("[INFO] Loading csyq/LifelongAgentBench / db_bench ...")
    return load_db_bench_entries(use_hf=True, split_name=split)


def load_from_dataset_dir(dataset_dir: str, split: str = "train") -> dict:
    """Load normalized entries from a local save_to_disk db_bench directory."""
    return load_db_bench_entries(dataset_dir=dataset_dir, split_name=split)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_sample(entry: dict, pred_answer: Optional[str], use_gt: bool) -> bool:
    """Run the offline diagnostic for one DB-Bench sample."""
    answer_info = entry.get("answer_info", {})
    answer_md5 = answer_info.get("md5")
    answer_direct = answer_info.get("direct")

    if use_gt:
        # Ground truth mode: answer type determines what 'correct' means
        if answer_md5 is not None:
            # Dataset sanity mode: the ground-truth DML target is valid by construction.
            return True
        else:
            # DIRECT type (SELECT): use ground truth rows
            assert answer_direct is not None
            gt_str = format_direct_answer_rows(answer_direct)
            return DirectTypeAnswerValidator.validate(gt_str, answer_direct)

    if pred_answer is None:
        return False

    if answer_md5 is not None:
        # The caller must provide an externally observed post-execution MD5.
        return pred_answer.strip() == answer_md5.strip()
    else:
        # DIRECT type: validate against ground truth rows
        assert answer_direct is not None
        return DirectTypeAnswerValidator.validate(pred_answer, answer_direct)


def run_evaluation(
    entries: dict,
    preds: Optional[dict],
    use_gt: bool,
    output_path: Optional[str] = None,
) -> dict:
    skill_count: dict[str, int] = defaultdict(int)
    skill_correct: dict[str, int] = defaultdict(int)
    n_total = n_correct = 0
    results = []

    for sample_id, entry in entries.items():
        skill_list = entry.get("skill_list", [])
        pred_answer = None
        if preds and sample_id in preds:
            pred_answer = preds[sample_id].get("pred_answer")

        correct = evaluate_sample(entry, pred_answer, use_gt)
        n_total += 1
        if correct:
            n_correct += 1
        for skill in skill_list:
            skill_count[skill] += 1
            if correct:
                skill_correct[skill] += 1
        results.append({"sample_id": sample_id, "correct": correct,
                        "skill_list": skill_list})

    overall_acc = n_correct / n_total if n_total > 0 else 0.0
    skill_acc = {
        sk: round(skill_correct[sk] / skill_count[sk], 4)
        for sk in skill_count if skill_count[sk] > 0
    }
    metrics = {
        "overall_accuracy": round(overall_acc, 4),
        "n_correct": n_correct,
        "n_total": n_total,
        "per_skill_accuracy": skill_acc,
        "per_skill_count": dict(skill_count),
    }
    print("\n===== DB-Bench Evaluation Results =====")
    print(f"  Overall Accuracy: {overall_acc:.4f}  ({n_correct}/{n_total})")
    print(f"  Per-skill accuracy (top 10):")
    for sk, acc in list(skill_acc.items())[:10]:
        print(f"    {sk:45s}: {acc:.4f}  ({skill_correct[sk]}/{skill_count[sk]})")
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"metrics": metrics, "results": results}, f,
                      indent=2, ensure_ascii=False)
        print(f"  Results saved to: {output_path}")
    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Offline DB-Bench artifact and dataset diagnostic"
    )
    parser.add_argument("--data_file", default=None,
                        help="Path to entry_dict.json (project data directory)")
    parser.add_argument("--data_dir", default=None,
                        help="Path to local db_bench save_to_disk directory")
    parser.add_argument("--use_hf", action="store_true",
                        help="Load dataset from HuggingFace instead of local file")
    parser.add_argument("--split", default="train",
                        help="Dataset split to load when using --use_hf or --data_dir")
    parser.add_argument("--preds", default=None,
                        help="JSONL with SELECT answers or externally observed DML MD5 values")
    parser.add_argument("--use_gt", action="store_true",
                        help="Dataset/parser sanity check; DML rows pass by construction")
    parser.add_argument("--output", default=None,
                        help="Path to save JSON results")
    args = parser.parse_args()

    if not args.preds and not args.use_gt:
        parser.error("Provide --preds <file> or --use_gt")
    if args.use_gt:
        print(
            "[INFO] --use_gt is a dataset/parser sanity check; it is not an "
            "official DB-Bench accuracy run and DML rows pass by construction."
        )

    # Load dataset
    if args.use_hf:
        entries = load_from_hf(split=args.split)
    elif args.data_dir:
        entries = load_from_dataset_dir(args.data_dir, split=args.split)
    elif args.data_file:
        entries = load_from_json(args.data_file)
    else:
        default_dataset_dir = resolve_db_bench_dataset_path()
        if default_dataset_dir.exists():
            print(f"[INFO] Using local db_bench dataset at {default_dataset_dir}")
            entries = load_from_dataset_dir(str(default_dataset_dir), split=args.split)
        else:
            parser.error("Provide --data_file <path>, --data_dir <path>, or --use_hf")

    # Load predictions
    preds = None
    if args.preds:
        preds = {}
        with open(args.preds, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    preds[str(rec["sample_id"])] = rec

    run_evaluation(entries, preds, args.use_gt, args.output)


if __name__ == "__main__":
    main()
