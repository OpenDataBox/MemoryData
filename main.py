import os
import yaml
import dotenv
import time
import json
import subprocess
import sys
import traceback
from argparse import ArgumentParser
from collections.abc import Mapping
from pathlib import Path
from utils.initialization import (
    load_existing_results, 
    create_agent_and_fetch_data, 
    setup_configs_and_directories, 
    generate_agent_save_folder, 
    initialize_and_memorize_agent
)
from tqdm import tqdm
from collections import defaultdict
import logging
import numpy as np
from evaluation.eval_other_utils import metrics_summarization
from evaluation.result_aggregation import (
    _build_locomo_category_breakdown,
    _build_membench_breakdown,
    _build_membench_native_rtwt_sidecar,
    _coerce_float,
    _coerce_int,
)
from utils.runtime_errors import is_fatal_runtime_error

# Configure logging
logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
    datefmt='%m/%d/%Y %H:%M:%S'
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Load environment variables
dotenv.load_dotenv()

BACKFILL_LONGMEMEVAL_RECALL_METHODS = (
    ("simplemem", "SimpleMem"),
    ("lightmem", "LightMem"),
    ("mem0", "Mem0"),
    ("cognee", "Cognee"),
    ("memoryos", "MemoryOS"),
    ("memochat", "MemoChat"),
)


def parse_command_line_arguments():
    """Parse and return command line arguments."""
    parser = ArgumentParser()
    parser.add_argument('--agent_config', type=str, default='config/reference_long_context_agent.yaml',
                       help='Path to agent configuration file')
    parser.add_argument('--dataset_config', type=str, default='benchmark/memoryagentbench/Accurate_Retrieval/config/EventQA/Eventqa_full.yaml',
                       help='Path to dataset configuration file')
    parser.add_argument('--chunk_size_ablation', type=int, default=0,
                       help='Override chunk size for ablation studies (0 = use config default)')
    parser.add_argument('--max_test_queries_ablation', type=int, default=0,
                       help='Limit maximum test queries for ablation studies (0 = no limit)')
    parser.add_argument(
        '--artifact_root',
        type=str,
        default='',
        help='Optional top-level artifact root override. Keeps inner results/agents/logs layout unchanged.',
    )
    parser.add_argument('--force', action='store_true', default=False,
                       help='Full-reset re-run: delete saved results, rebuild local agent state, and reset supported external persistence')
    parser.add_argument('--retry_failed_queries', action='store_true', default=False,
                       help='When resuming, retry previously failed queries instead of skipping them')
    parser.add_argument('--backfill_longmemeval_recall_debug', action='store_true', default=False,
                       help='Reuse saved state to rerun queries and backfill LongMemEval recall debug files without touching the main results JSON')
    return parser.parse_args()


def _load_dataset_config_for_dispatch(dataset_config_path):
    """Load only the dataset identity needed to select the execution pipeline."""
    path = Path(dataset_config_path).expanduser()
    with path.open("r", encoding="utf-8") as config_file:
        dataset_config = yaml.safe_load(config_file)
    if not isinstance(dataset_config, dict):
        raise ValueError(f"Dataset config root must be a mapping: {path}")
    return dataset_config


def _is_db_bench_config(dataset_config):
    dataset = str(dataset_config.get("dataset") or "").strip().lower()
    sub_dataset = str(dataset_config.get("sub_dataset") or "").strip().lower()
    return dataset == "lifelongagentbench" and sub_dataset == "db_bench"


def _run_db_bench_via_isolated_runner(args):
    """Delegate DB-Bench while keeping its official imports process-isolated."""
    if args.force:
        raise ValueError(
            "--force is not supported for DB-Bench because its output directory contains "
            "a manifest, ordered history, and method state. Use a new --artifact_root; "
            "normal main.py DB-Bench runs resume only after strict validation."
        )
    if args.chunk_size_ablation:
        raise ValueError(
            "--chunk_size_ablation is not supported for DB-Bench; set chunk_size in "
            "the DB-Bench dataset YAML so the effective configuration is fingerprinted."
        )
    if args.retry_failed_queries:
        raise ValueError(
            "--retry_failed_queries is not supported for DB-Bench. Its strict ordered "
            "resume already retries the failed tail sample without rewriting later "
            "lifelong history; rerun without this flag, or use a new --artifact_root "
            "for a clean run."
        )
    if args.backfill_longmemeval_recall_debug:
        raise ValueError(
            "--backfill_longmemeval_recall_debug is only supported for LongMemEval."
        )

    command = [
        sys.executable,
        "-m",
        "benchmark.lifelongagentbench.db_bench.run",
        "--agent-config",
        args.agent_config,
        "--dataset-config",
        args.dataset_config,
        "--resume",
    ]
    if args.artifact_root:
        command.extend(["--artifact-root", args.artifact_root])
    if args.max_test_queries_ablation > 0:
        command.extend(
            ["--max-samples", str(args.max_test_queries_ablation)]
        )

    logger.info("Dispatching LifelongAgentBench DB-Bench through its isolated runner")
    completed = subprocess.run(command, check=False)
    if completed.returncode:
        raise SystemExit(completed.returncode)


def should_skip_context(force_rerun, context_index, completed_context_ids):
    """Determine if we should skip a context that has already been processed."""
    return not force_rerun and context_index in completed_context_ids


def should_skip_query(query_index, skipped_query_ids):
    """Determine if we should skip a query that has already been processed."""
    return query_index in skipped_query_ids


def has_reached_query_limit(max_queries, current_query_index):
    """Determine if we should stop processing due to reaching the query limit."""
    return max_queries > 0 and current_query_index >= max_queries


def _resolve_backfill_longmemeval_method(agent_name):
    normalized_agent_name = str(agent_name or "").strip().lower()
    for method_key, display_name in BACKFILL_LONGMEMEVAL_RECALL_METHODS:
        if method_key in normalized_agent_name:
            return method_key, display_name
    return None, None


def save_results_to_file(output_path, agent_config, dataset_config, results, metrics, time_cost_list, start_time):
    """Save current results to the output file."""
    # Calculate averaged metrics for logging
    averaged_metrics = {
        key: np.mean(values) * (1 if ("_len" in key) or ("_time" in key) else 100) 
        for key, values in metrics.items()
    }
    
    # Log current metrics
    for key, value in averaged_metrics.items():
        logger.info(f"{key}: {value:.02f}")
    
    # Prepare output data structure
    time_cost_list.append(time.time() - start_time)
    output_data = {
        "agent_config": agent_config,
        "dataset_config": dataset_config,
        "data": results,
        "metrics": metrics,
        "time_cost": time_cost_list,
        "averaged_metrics": averaged_metrics,
    }

    locomo_breakdown = _build_locomo_category_breakdown(results)
    if locomo_breakdown is not None:
        output_data.update(locomo_breakdown)

    membench_breakdown = _build_membench_breakdown(results)
    if membench_breakdown is not None:
        output_data.update(membench_breakdown)

    membench_native_rtwt_sidecar = _build_membench_native_rtwt_sidecar(results)
    if membench_native_rtwt_sidecar is not None:
        output_data.update(membench_native_rtwt_sidecar)
    
    # Write to file
    with open(output_path, "w") as file:
        json.dump(output_data, file, indent=4)
    logger.info(f"Results saved at {output_path}")


def initialize_progress_tracking(output_path, dataset_config, all_query_answer_pairs, force_rerun, retry_failed_queries):
    """Return progress state, optionally discarding stale results for --force."""
    if force_rerun:
        if os.path.exists(output_path):
            os.remove(output_path)
            logger.info(f"--force enabled: removed existing results file {output_path}")
        return defaultdict(list), [], set(), set()

    return load_existing_results(
        output_path,
        dataset_config,
        all_query_answer_pairs,
        retry_failed_queries=retry_failed_queries,
    )


def _request_agent_query(agent, query, query_index, context_index, eval_metadata=None):
    """Call one method and validate the shared query-response contract."""
    query_start_time = time.perf_counter()
    agent_output = agent.send_message(
        query,
        memorizing=False,
        query_id=query_index,
        context_id=context_index,
        eval_metadata=eval_metadata,
    )
    query_wall_time_s = time.perf_counter() - query_start_time

    if not isinstance(agent_output, Mapping):
        raise TypeError(
            "Agent query response must be a mapping, got "
            f"{type(agent_output).__name__}"
        )
    if not isinstance(agent_output.get("output"), str):
        raise TypeError("Agent query response must contain a string 'output' field")
    return dict(agent_output), query_wall_time_s


def _summarize_agent_query(
    agent_output,
    query_wall_time_s,
    query,
    answer,
    dataset_config,
    metrics,
    results,
    query_index,
    context_index,
    qa_pair_id=None,
    eval_metadata=None,
    context_native_timing=None,
):
    """Apply benchmark-owned timing and scoring to a valid method response."""

    _attach_membench_native_rtwt_to_output(
        agent_output=agent_output,
        dataset_config=dataset_config,
        eval_metadata=eval_metadata,
        context_index=context_index,
        context_native_timing=context_native_timing,
        query_wall_time_s=query_wall_time_s,
    )
    
    # Calculate metrics and update results
    return metrics_summarization(
        agent_output, query, answer, dataset_config, metrics, results,
        query_index, context_index, qa_pair_id, eval_metadata=eval_metadata,
    )


def process_single_query(agent, query, answer, dataset_config, metrics, results,
                        query_index, context_index, qa_pair_id=None, eval_metadata=None,
                        context_native_timing=None):
    """Process a single query and update metrics and results."""
    agent_output, query_wall_time_s = _request_agent_query(
        agent,
        query,
        query_index,
        context_index,
        eval_metadata=eval_metadata,
    )
    return _summarize_agent_query(
        agent_output,
        query_wall_time_s,
        query,
        answer,
        dataset_config,
        metrics,
        results,
        query_index,
        context_index,
        qa_pair_id=qa_pair_id,
        eval_metadata=eval_metadata,
        context_native_timing=context_native_timing,
    )


def unpack_query_data(query_data):
    """Unpack query data handling both old and new formats."""
    if len(query_data) == 4:
        return query_data
    if len(query_data) == 3:
        return (*query_data, None)
    raise ValueError(f"Unexpected query tuple length: {len(query_data)}")


def build_failed_query_record(query, answer, query_index, context_index, exc, qa_pair_id=None, eval_metadata=None):
    """Create a result entry for a query that failed mid-run."""
    result_record = {
        "status": "failed",
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc(),
        "output": "",
        "input_len": 0,
        "output_len": 0,
        "memory_construction_time": 0,
        "query_time_len": 0,
        "answer": answer,
        "query": query,
        "query_id": query_index,
        "context_id": context_index,
        "pred": None,
        "judge": False,
    }
    if qa_pair_id is not None:
        result_record["qa_pair_id"] = qa_pair_id
    if eval_metadata is not None:
        result_record["eval_metadata"] = eval_metadata
        for key in ("_id", "domain", "sub_domain", "difficulty", "length", "slice", "branch", "sample_id"):
            if key in eval_metadata:
                result_record[key] = eval_metadata[key]
    return result_record


def process_queries_for_context(agent, query_answer_pairs, dataset_config, metrics, results,
                               query_index, context_index, skipped_query_ids, max_queries,
                               agent_config, output_path, time_cost_list, start_time,
                               context_native_timing=None):
    """Process all queries for a given context."""
    print(f"\n!!!!!Processing {len(query_answer_pairs)} queries for context {context_index}!!!!!\n")
    
    for query_data in tqdm(query_answer_pairs, total=len(query_answer_pairs)):
        query, answer, qa_pair_id, eval_metadata = unpack_query_data(query_data)
        
        # Skip queries that have already been processed
        if should_skip_query(query_index, skipped_query_ids):
            logger.info(f"!!!!!Query {query_index} already processed, skipping...\n")
            query_index += 1
            continue
        
        # Check if we've reached the query limit for ablation studies
        if has_reached_query_limit(max_queries, query_index):
            break
        
        # Method/runtime failures are recorded per query. Benchmark scoring and
        # persistence remain outside this boundary so integrity errors fail fast.
        fatal_query_error = None
        try:
            agent_output, query_wall_time_s = _request_agent_query(
                agent,
                query,
                query_index,
                context_index,
                eval_metadata=eval_metadata,
            )
        except Exception as exc:
            fatal_query_error = exc if is_fatal_runtime_error(exc) else None
            logger.exception(
                "Query %s failed for context %s; recording failure and %s.",
                query_index,
                context_index,
                "aborting the run" if fatal_query_error is not None else "continuing",
            )
            results.append(
                build_failed_query_record(
                    query=query,
                    answer=answer,
                    query_index=query_index,
                    context_index=context_index,
                    qa_pair_id=qa_pair_id,
                    eval_metadata=eval_metadata,
                    exc=exc,
                )
            )
        else:
            metrics, results = _summarize_agent_query(
                agent_output,
                query_wall_time_s,
                query,
                answer,
                dataset_config,
                metrics,
                results,
                query_index,
                context_index,
                qa_pair_id=qa_pair_id,
                eval_metadata=eval_metadata,
                context_native_timing=context_native_timing,
            )
        query_index += 1
        
        # Save results after each query (freq = 1)
        save_results_to_file(output_path, agent_config, dataset_config, results, 
                           metrics, time_cost_list, start_time)
        if fatal_query_error is not None:
            raise fatal_query_error
        
    return metrics, results, query_index


def process_context(context_index, context_chunks, query_answer_pairs, agent_config, dataset_config,
                   metrics, results, query_index, completed_context_ids, skipped_query_ids,
                   max_queries, output_path, time_cost_list, start_time, force_rerun, total_contexts):
    """Process a single context and its queries."""
    # Skip contexts that have already been fully processed
    if should_skip_context(force_rerun, context_index, completed_context_ids):
        logger.info(f"\n\n!!!!!Experiment {context_index} already finished, skipping...\n")
        return metrics, results, query_index + len(query_answer_pairs), False
    
    # Break early if we've reached the query limit
    if has_reached_query_limit(max_queries, query_index):
        return metrics, results, query_index, True
    
    # Initialize agent for the current context
    agent_save_folder = generate_agent_save_folder(agent_config, dataset_config, context_index)
    agent, context_native_timing = initialize_and_memorize_agent(
        agent_config,
        dataset_config,
        agent_save_folder,
        context_chunks,
        context_index,
        total_contexts,
        force_rebuild=force_rerun,
    )
    
    # Process all queries for this context
    metrics, results, query_index = process_queries_for_context(
        agent, query_answer_pairs, dataset_config, metrics, results,
        query_index, context_index, skipped_query_ids, max_queries,
        agent_config, output_path, time_cost_list, start_time,
        context_native_timing=context_native_timing,
    )
    
    return metrics, results, query_index, False


def _attach_membench_native_rtwt_to_output(
    agent_output,
    dataset_config,
    eval_metadata,
    context_index,
    context_native_timing,
    query_wall_time_s,
):
    """Attach runner-boundary MemBench native RT/WT sidecar fields to query outputs."""
    if not isinstance(agent_output, dict):
        return
    if str(dataset_config.get("dataset", "")).lower() != "membench":
        return
    if (eval_metadata or {}).get("dataset") != "membench_qa":
        return

    agent_output["membench_native_read_time_s"] = round(float(query_wall_time_s), 6)
    agent_output["membench_native_context_key"] = (
        (eval_metadata or {}).get("sample_id")
        or context_index
    )

    if not context_native_timing:
        return

    total_write_time_s = _coerce_float(context_native_timing.get("total_write_time_s"))
    mean_write_time_s = _coerce_float(context_native_timing.get("mean_write_time_s"))
    total_write_ops = _coerce_int(context_native_timing.get("total_write_ops"))
    timing_source = context_native_timing.get("timing_source")

    if total_write_time_s is not None:
        agent_output["membench_native_write_time_total_s"] = round(total_write_time_s, 6)
    if mean_write_time_s is not None:
        agent_output["membench_native_write_time_mean_s"] = round(mean_write_time_s, 6)
    if total_write_ops is not None:
        agent_output["membench_native_write_ops"] = total_write_ops
    if timing_source is not None:
        agent_output["membench_native_timing_source"] = timing_source


def _validate_backfill_longmemeval_request(args, agent_config, dataset_config):
    """Validate the query-only LongMemEval recall backfill mode."""
    from evaluation.longmemeval.memoryagentbench_longmemeval_recall import (
        supports_memoryagentbench_longmemeval_recall,
    )

    if args.force:
        raise ValueError(
            "--force cannot be combined with --backfill_longmemeval_recall_debug; "
            "this mode only reuses existing saved state."
        )

    if not supports_memoryagentbench_longmemeval_recall(dataset_config):
        raise ValueError(
            "--backfill_longmemeval_recall_debug only supports MemoryAgentBench / LongMemEval datasets."
        )

    _, method_label = _resolve_backfill_longmemeval_method(agent_config.get("agent_name"))
    if method_label is None:
        supported_methods = ", ".join(label for _, label in BACKFILL_LONGMEMEVAL_RECALL_METHODS)
        raise ValueError(
            "--backfill_longmemeval_recall_debug currently supports only: "
            f"{supported_methods}."
        )

    if args.retry_failed_queries:
        logger.info(
            "--retry_failed_queries is ignored in backfill mode because no main results JSON is loaded."
        )

    return method_label


def _run_backfill_longmemeval_recall_debug(
    args,
    agent_config,
    dataset_config,
    all_context_chunks,
    all_query_answer_pairs,
):
    """Reuse saved agent state, rerun queries, and backfill LongMemEval recall debug files."""
    from evaluation.longmemeval.memoryagentbench_longmemeval_recall import (
        build_score_debug_report,
        default_score_outfile,
        write_report,
    )

    method_label = _validate_backfill_longmemeval_request(args, agent_config, dataset_config)
    logger.info("Starting LongMemEval recall backfill for %s", method_label)

    max_queries = args.max_test_queries_ablation
    total_contexts = len(all_context_chunks)
    query_index = 0
    successful_queries = 0
    failed_queries = []
    debug_dir = None

    for context_index, (context_chunks, query_answer_pairs) in enumerate(
        tqdm(zip(all_context_chunks, all_query_answer_pairs), total=total_contexts)
    ):
        if has_reached_query_limit(max_queries, query_index):
            break

        agent_save_folder = generate_agent_save_folder(agent_config, dataset_config, context_index)
        agent, _ = initialize_and_memorize_agent(
            agent_config,
            dataset_config,
            agent_save_folder,
            context_chunks,
            context_index,
            total_contexts,
            force_rebuild=False,
            load_existing_only=True,
            backfill_longmemeval_recall_debug=True,
        )
        if debug_dir is None:
            debug_dir = Path(agent._get_retrieval_debug_root()).resolve()
            debug_dir.mkdir(parents=True, exist_ok=True)

        for query_data in tqdm(query_answer_pairs, total=len(query_answer_pairs), leave=False):
            query, _answer, _qa_pair_id, eval_metadata = unpack_query_data(query_data)
            if has_reached_query_limit(max_queries, query_index):
                break

            try:
                agent.send_message(
                    query,
                    memorizing=False,
                    query_id=query_index,
                    context_id=context_index,
                    eval_metadata=eval_metadata,
                )
                successful_queries += 1
            except Exception as exc:
                logger.exception(
                    "LongMemEval recall backfill query %s failed for context %s.",
                    query_index,
                    context_index,
                )
                failed_queries.append(
                    {
                        "query_id": query_index,
                        "context_id": context_index,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
            query_index += 1

    if debug_dir is None:
        raise RuntimeError("Backfill mode did not initialize any agent, so no debug directory was created.")

    report = build_score_debug_report(
        debug_dir=debug_dir,
        max_queries=max_queries or None,
        allow_missing_debug=False,
    )
    report["backfill_method"] = method_label
    report["backfill_successful_queries"] = successful_queries
    report["backfill_failed_queries"] = failed_queries

    report_path = write_report(report, default_score_outfile(None, debug_dir))
    logger.info("LongMemEval recall backfill report saved at %s", report_path)
    if failed_queries:
        logger.warning(
            "LongMemEval recall backfill finished with %s failed queries; see %s",
            len(failed_queries),
            report_path,
        )
    else:
        logger.info(
            "LongMemEval recall backfill completed successfully for %s queries.",
            successful_queries,
        )

    return report, report_path


def main():
    """Main function to run the memory agent benchmark evaluation."""
    # Parse command line arguments and setup configurations
    args = parse_command_line_arguments()
    dispatch_config = _load_dataset_config_for_dispatch(args.dataset_config)
    if _is_db_bench_config(dispatch_config):
        _run_db_bench_via_isolated_runner(args)
        return

    agent_config, dataset_config, output_path = setup_configs_and_directories(args)
    
    # Create agent and fetch evaluation data
    start_time, all_context_chunks, all_query_answer_pairs = create_agent_and_fetch_data(
        agent_config, dataset_config
    )

    if args.backfill_longmemeval_recall_debug:
        _run_backfill_longmemeval_recall_debug(
            args,
            agent_config,
            dataset_config,
            all_context_chunks,
            all_query_answer_pairs,
        )
        logger.info(f"Total time taken: {time.time() - start_time}")
        return
    
    # Load existing results and initialize tracking variables
    time_cost_list = []
    metrics, results, completed_context_ids, skipped_query_ids = initialize_progress_tracking(
        output_path, dataset_config, all_query_answer_pairs, args.force, args.retry_failed_queries
    )
    
    # Start evaluation loop - process each context and its associated queries
    query_index = 0  # Tracks total queries processed across all contexts
    total_contexts = len(all_context_chunks)
    
    for context_index, (context_chunks, query_answer_pairs) in enumerate(
        tqdm(zip(all_context_chunks, all_query_answer_pairs), total=total_contexts)
    ):
        metrics, results, query_index, should_break = process_context(
            context_index, context_chunks, query_answer_pairs, agent_config, dataset_config,
            metrics, results, query_index, completed_context_ids, skipped_query_ids,
            args.max_test_queries_ablation, output_path, time_cost_list, start_time,
            args.force, total_contexts
        )
        
        if should_break:
            break

    _maybe_generate_post_run_reports(output_path, dataset_config)
    
    # Log completion
    logger.info(f"Total time taken: {time.time() - start_time}")


def _maybe_generate_post_run_reports(output_path, dataset_config):
    """Generate supplementary evaluation reports for datasets that support them."""
    try:
        from evaluation.longmemeval.memoryagentbench_longmemeval_recall import (
            generate_memoryagentbench_longmemeval_recall_report,
            supports_memoryagentbench_longmemeval_recall,
        )
    except ImportError:
        logger.exception("Failed to import supplementary LongMemEval recall report generator.")
        raise

    if not supports_memoryagentbench_longmemeval_recall(dataset_config):
        return

    report, report_path = generate_memoryagentbench_longmemeval_recall_report(
        output_path,
        raise_on_error=False,
    )
    status = report.get("status", "unknown")
    if status == "error":
        logger.error(
            "LongMemEval recall report generation failed; wrote diagnostic file at %s (%s)",
            report_path,
            report.get("details", "no details"),
        )
    elif status == "skipped":
        logger.info(
            "LongMemEval recall report skipped (%s); wrote status file at %s",
            report.get("reason", "unknown"),
            report_path,
        )
    else:
        logger.info("LongMemEval recall report saved at %s", report_path)


if __name__ == '__main__':
    main()
