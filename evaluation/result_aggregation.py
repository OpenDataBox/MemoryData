"""Aggregate benchmark result records into stable summary blocks."""

from collections import defaultdict

import numpy as np

from utils.locomo_utils import get_locomo_category_label


def _build_locomo_category_breakdown(results):
    """Aggregate LoCoMo QA and recall metrics by category for convenient reporting."""
    f1_values = defaultdict(list)
    recall_values = defaultdict(lambda: defaultdict(list))
    category_counts = defaultdict(int)

    for result in results:
        if result.get("status") == "failed":
            continue
        eval_metadata = result.get("eval_metadata") or {}
        if eval_metadata.get("dataset") != "locomo_qa":
            continue

        category = str(eval_metadata.get("category") or "unknown")
        category_counts[category] += 1

        if "f1" in result:
            f1_values[category].append(float(result["f1"]))

        for metric_name, metric_value in result.items():
            if metric_name.startswith("locomo_recall@"):
                recall_values[metric_name][category].append(float(metric_value))

    if not category_counts:
        return None

    def _average_with_count(bucket):
        return {
            category: {
                "value": round(float(np.mean(values)) * 100, 2),
                "count": len(values),
            }
            for category, values in sorted(bucket.items())
            if values
        }

    return {
        "locomo_category_labels": {
            category: get_locomo_category_label(category)
            for category in sorted(category_counts.keys())
        },
        "locomo_category_counts": {category: count for category, count in sorted(category_counts.items())},
        "locomo_f1_by_category": _average_with_count(f1_values),
        "locomo_recall_by_category": {
            metric_name: _average_with_count(category_map)
            for metric_name, category_map in sorted(recall_values.items())
        },
    }


def _build_membench_breakdown(results):
    """Aggregate MemBench accuracy, recall, and overhead into stable summary blocks."""
    slice_counts = defaultdict(int)
    slice_branch_counts = defaultdict(int)
    accuracy_by_slice = defaultdict(list)
    accuracy_by_slice_branch = defaultdict(list)
    recall_by_slice = defaultdict(lambda: defaultdict(list))
    recall_by_slice_branch = defaultdict(lambda: defaultdict(list))
    overhead_by_slice = defaultdict(lambda: defaultdict(list))
    overhead_by_slice_branch = defaultdict(lambda: defaultdict(list))
    total_write_ops_by_slice = defaultdict(int)
    total_write_ops_by_slice_branch = defaultdict(int)
    total_read_ops_by_slice = defaultdict(int)
    total_read_ops_by_slice_branch = defaultdict(int)

    overall_accuracy = []
    overall_recall = defaultdict(list)
    overall_overhead = defaultdict(list)
    overall_total_write_ops = 0
    overall_total_read_ops = 0

    overhead_field_map = {
        "avg_memory_construction_time_s": "memory_construction_time",
        "avg_query_time_s": "query_time_len",
        "avg_write_time_per_op_s": "membench_write_time_per_op_s",
        "avg_read_time_per_op_s": "membench_read_time_per_op_s",
        "avg_total_overhead_time_s": "membench_total_overhead_time_s",
        "avg_input_tokens": "input_len",
        "avg_output_tokens": "output_len",
    }
    eval_overhead_field_map = {
        "avg_context_chunk_count": "context_chunk_count",
        "avg_context_length": "context_length",
        "avg_session_count": "session_count",
    }

    for result in results:
        if result.get("status") == "failed":
            continue
        eval_metadata = result.get("eval_metadata") or {}
        if eval_metadata.get("dataset") != "membench_qa":
            continue

        slice_name = str(eval_metadata.get("slice") or "unknown")
        branch_name = str(eval_metadata.get("branch") or "unknown")
        slice_branch_key = f"{slice_name}/{branch_name}"

        slice_counts[slice_name] += 1
        slice_branch_counts[slice_branch_key] += 1

        if "exact_match" in result:
            exact_match = float(result["exact_match"])
            accuracy_by_slice[slice_name].append(exact_match)
            accuracy_by_slice_branch[slice_branch_key].append(exact_match)
            overall_accuracy.append(exact_match)

        for metric_name, metric_value in result.items():
            if not metric_name.startswith("membench_recall@"):
                continue
            recall_value = float(metric_value)
            recall_by_slice[metric_name][slice_name].append(recall_value)
            recall_by_slice_branch[metric_name][slice_branch_key].append(recall_value)
            overall_recall[metric_name].append(recall_value)

        for summary_name, result_field in overhead_field_map.items():
            _append_numeric_value(overhead_by_slice[summary_name][slice_name], result.get(result_field))
            _append_numeric_value(overhead_by_slice_branch[summary_name][slice_branch_key], result.get(result_field))
            _append_numeric_value(overall_overhead[summary_name], result.get(result_field))

        for summary_name, eval_field in eval_overhead_field_map.items():
            eval_value = eval_metadata.get(eval_field)
            _append_numeric_value(overhead_by_slice[summary_name][slice_name], eval_value)
            _append_numeric_value(overhead_by_slice_branch[summary_name][slice_branch_key], eval_value)
            _append_numeric_value(overall_overhead[summary_name], eval_value)

        context_chunk_count = _coerce_int(eval_metadata.get("context_chunk_count"))
        if context_chunk_count is not None:
            total_write_ops_by_slice[slice_name] += context_chunk_count
            total_write_ops_by_slice_branch[slice_branch_key] += context_chunk_count
            overall_total_write_ops += context_chunk_count

        total_read_ops_by_slice[slice_name] += 1
        total_read_ops_by_slice_branch[slice_branch_key] += 1
        overall_total_read_ops += 1

    if not slice_counts:
        return None

    overall_summary = {
        "count": int(sum(slice_counts.values())),
        "accuracy": _safe_mean(overall_accuracy, scale=100),
        "total_write_ops": overall_total_write_ops,
        "total_read_ops": overall_total_read_ops,
    }
    for metric_name, values in sorted(overall_recall.items()):
        overall_summary[metric_name] = _safe_mean(values, scale=100)
    for summary_name, values in sorted(overall_overhead.items()):
        overall_summary[summary_name] = _safe_mean(values, scale=1)

    return {
        "membench_slice_counts": dict(sorted(slice_counts.items())),
        "membench_slice_branch_counts": dict(sorted(slice_branch_counts.items())),
        "membench_accuracy_by_slice": _average_with_count(accuracy_by_slice, scale=100),
        "membench_accuracy_by_slice_branch": _average_with_count(accuracy_by_slice_branch, scale=100),
        "membench_recall_by_slice": {
            metric_name: _average_with_count(grouped_values, scale=100)
            for metric_name, grouped_values in sorted(recall_by_slice.items())
        },
        "membench_recall_by_slice_branch": {
            metric_name: _average_with_count(grouped_values, scale=100)
            for metric_name, grouped_values in sorted(recall_by_slice_branch.items())
        },
        "membench_overhead_by_slice": {
            summary_name: _average_with_count(grouped_values, scale=1)
            for summary_name, grouped_values in sorted(overhead_by_slice.items())
        },
        "membench_overhead_by_slice_branch": {
            summary_name: _average_with_count(grouped_values, scale=1)
            for summary_name, grouped_values in sorted(overhead_by_slice_branch.items())
        },
        "membench_total_write_ops_by_slice": dict(sorted(total_write_ops_by_slice.items())),
        "membench_total_write_ops_by_slice_branch": dict(sorted(total_write_ops_by_slice_branch.items())),
        "membench_total_read_ops_by_slice": dict(sorted(total_read_ops_by_slice.items())),
        "membench_total_read_ops_by_slice_branch": dict(sorted(total_read_ops_by_slice_branch.items())),
        "membench_overall_summary": overall_summary,
    }


def _build_membench_native_rtwt_sidecar(results):
    """Aggregate runner-boundary MemBench RT/WT sidecar measurements."""
    overall_bucket = _create_native_rtwt_bucket()
    slice_buckets = defaultdict(_create_native_rtwt_bucket)
    slice_branch_buckets = defaultdict(_create_native_rtwt_bucket)
    seen_write_context_keys = set()
    has_any_values = False

    for result in results:
        if result.get("status") == "failed":
            continue
        eval_metadata = result.get("eval_metadata") or {}
        if eval_metadata.get("dataset") != "membench_qa":
            continue

        slice_name = str(eval_metadata.get("slice") or "unknown")
        branch_name = str(eval_metadata.get("branch") or "unknown")
        slice_branch_key = f"{slice_name}/{branch_name}"

        read_time_s = _coerce_float(result.get("membench_native_read_time_s"))
        if read_time_s is not None:
            _accumulate_native_read_time(overall_bucket, read_time_s)
            _accumulate_native_read_time(slice_buckets[slice_name], read_time_s)
            _accumulate_native_read_time(slice_branch_buckets[slice_branch_key], read_time_s)
            has_any_values = True

        context_key = _resolve_membench_native_context_key(result, eval_metadata)
        if context_key in seen_write_context_keys:
            continue

        write_time_total_s = _coerce_float(result.get("membench_native_write_time_total_s"))
        write_ops = _coerce_int(result.get("membench_native_write_ops"))
        if write_time_total_s is None or write_ops is None or write_ops <= 0:
            continue

        seen_write_context_keys.add(context_key)
        _accumulate_native_write_time(overall_bucket, write_time_total_s, write_ops)
        _accumulate_native_write_time(slice_buckets[slice_name], write_time_total_s, write_ops)
        _accumulate_native_write_time(slice_branch_buckets[slice_branch_key], write_time_total_s, write_ops)
        has_any_values = True

    if not has_any_values:
        return None

    return {
        "membench_native_rtwt_sidecar_definition": {
            "write_time": "Wall-clock time around each memorization call: agent.send_message(chunk, memorizing=True).",
            "read_time": "Wall-clock time around each query call: agent.send_message(query, memorizing=False). Depending on agent internals this may include retrieval plus answer generation.",
            "note": "This sidecar complements the unified overhead metrics and is stored separately to preserve benchmark-style RT/WT reporting.",
        },
        "membench_native_rtwt_sidecar_overall": _finalize_native_rtwt_bucket(overall_bucket),
        "membench_native_rtwt_sidecar_by_slice": {
            key: _finalize_native_rtwt_bucket(bucket)
            for key, bucket in sorted(slice_buckets.items())
            if _bucket_has_native_rtwt_values(bucket)
        },
        "membench_native_rtwt_sidecar_by_slice_branch": {
            key: _finalize_native_rtwt_bucket(bucket)
            for key, bucket in sorted(slice_branch_buckets.items())
            if _bucket_has_native_rtwt_values(bucket)
        },
    }


def _create_native_rtwt_bucket():
    return {
        "total_write_time_s": 0.0,
        "total_read_time_s": 0.0,
        "total_write_ops": 0,
        "total_read_ops": 0,
        "contexts_with_write_sidecar": 0,
        "queries_with_read_sidecar": 0,
    }


def _accumulate_native_write_time(bucket, write_time_total_s, write_ops):
    bucket["total_write_time_s"] += float(write_time_total_s)
    bucket["total_write_ops"] += int(write_ops)
    bucket["contexts_with_write_sidecar"] += 1


def _accumulate_native_read_time(bucket, read_time_s):
    bucket["total_read_time_s"] += float(read_time_s)
    bucket["total_read_ops"] += 1
    bucket["queries_with_read_sidecar"] += 1


def _bucket_has_native_rtwt_values(bucket):
    return bool(bucket["total_write_ops"] or bucket["total_read_ops"])


def _finalize_native_rtwt_bucket(bucket):
    total_write_ops = int(bucket["total_write_ops"])
    total_read_ops = int(bucket["total_read_ops"])
    total_write_time_s = round(float(bucket["total_write_time_s"]), 6)
    total_read_time_s = round(float(bucket["total_read_time_s"]), 6)
    return {
        "mean_write_time_s": round(total_write_time_s / total_write_ops, 6) if total_write_ops else None,
        "mean_read_time_s": round(total_read_time_s / total_read_ops, 6) if total_read_ops else None,
        "total_write_time_s": total_write_time_s,
        "total_read_time_s": total_read_time_s,
        "total_write_ops": total_write_ops,
        "total_read_ops": total_read_ops,
        "contexts_with_write_sidecar": int(bucket["contexts_with_write_sidecar"]),
        "queries_with_read_sidecar": int(bucket["queries_with_read_sidecar"]),
    }


def _resolve_membench_native_context_key(result, eval_metadata):
    return (
        result.get("membench_native_context_key")
        or result.get("context_id")
        or eval_metadata.get("sample_id")
        or eval_metadata.get("qa_pair_id")
        or id(result)
    )


def _average_with_count(bucket, scale):
    """Return grouped averages with sample counts."""
    return {
        group_key: {
            "value": _safe_mean(values, scale=scale),
            "count": len(values),
        }
        for group_key, values in sorted(bucket.items())
        if values
    }


def _safe_mean(values, scale=1):
    if not values:
        return None
    return round(float(np.mean(values)) * scale, 4)


def _append_numeric_value(bucket, value):
    try:
        bucket.append(float(value))
    except (TypeError, ValueError):
        return


def _coerce_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
