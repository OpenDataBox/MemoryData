"""Run the official interactive DB-Bench with any shared AgentWrapper method."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Mapping

import yaml

from benchmark.lifelongagentbench.db_bench.data import (
    dataset_sha256,
    load_validated_entries,
    materialize_official_json,
    select_prefix,
)
from benchmark.lifelongagentbench.db_bench.result_writer import ResultWriter
from utils.artifact_paths import rebase_legacy_artifact_path
from evaluation.lifelongagentbench.eval_db_bench import (
    aggregate_summary,
    sql_exact_match,
)


LOGGER = logging.getLogger("memorydata.db_bench")
REPO_ROOT = Path(__file__).resolve().parents[3]
BUNDLED_UPSTREAM_ROOT = Path(__file__).resolve().parents[1] / "source"
RUN_OUTPUT_NAMES = frozenset(
    {
        "artifacts",
        "dbbench_chat_history_items.json",
        "dbbench_entry_dict.json",
        "environment.json",
        "errors.jsonl",
        "method_outputs",
        "predictions.jsonl",
        "run.log",
        "run_manifest.json",
        "summary.json",
        "summary_verified.json",
    }
)
SOURCE_FINGERPRINT_SUFFIXES = frozenset(
    {".json", ".py", ".toml", ".txt", ".yaml", ".yml"}
)
COMMON_RUNTIME_SOURCE_ROOTS = (
    "benchmark/lifelongagentbench/db_bench",
    "benchmark/lifelongagentbench/loader.py",
    "benchmark/lifelongagentbench/source",
    "benchmark/memoryagentbench/prompts/benchmark_templates.py",
    "evaluation/lifelongagentbench/eval_db_bench.py",
    "evaluation/lifelongagentbench/verify_db_bench.py",
    "environment.yml",
    "environment-memos.yml",
    "requirements.txt",
    "utils",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LifelongAgentBench DB-Bench with a shared agent config"
    )
    parser.add_argument("--agent-config", required=True)
    parser.add_argument(
        "--dataset-config",
        default=str(Path(__file__).parent / "config" / "DBBench.yaml"),
    )
    parser.add_argument(
        "--lifelong-agent-bench-root",
        help=(
            "Optional clean upstream checkout for development comparison; "
            "formal runs use the bundled pinned source by default"
        ),
    )
    parser.add_argument("--data-file")
    parser.add_argument("--dataset-dir")
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument("--output-dir")
    output_group.add_argument("--artifact-root")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args()


def _load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return config


def _setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(output_dir / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    LOGGER.handlers.clear()
    LOGGER.addHandler(stream)
    LOGGER.addHandler(file_handler)
    LOGGER.setLevel(logging.INFO)


def _require_optional_dependencies() -> None:
    if sys.version_info < (3, 11):
        raise RuntimeError(
            "Official LifelongAgentBench requires Python 3.11 or newer "
            "because it imports enum.StrEnum."
        )
    failures = []
    for module, package in (
        ("colorama", "colorama"),
        ("docker", "docker"),
        ("mysql.connector", "mysql-connector-python"),
        ("sqlglot", "sqlglot"),
        ("tiktoken", "tiktoken"),
        ("openai", "openai"),
        ("httpx", "httpx"),
        ("httpcore._backends.sync", "httpcore"),
    ):
        try:
            importlib.import_module(module)
        except Exception as exc:
            failures.append(
                f"{package} ({module}: {type(exc).__name__}: {exc})"
            )
    if failures:
        raise RuntimeError(
            "DB-Bench runtime dependencies failed to import: "
            + "; ".join(failures)
            + ". Install the repository requirements.txt, or use "
            "environment-memos.yml when running the MemOS preset."
        )


def _git_commit(path: Path) -> str:
    if not (path / ".git").exists():
        raise RuntimeError(f"Expected a Git checkout root, but no .git exists at {path}")
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def _memorydata_revision(path: Path) -> str:
    """Return the checkout revision, or a stable marker for a source archive."""
    if not (path / ".git").exists():
        return "source_archive"
    return _git_commit(path)


def _source_tree_sha256(root: Path, relative_files: list[str]) -> str:
    digest = hashlib.sha256()
    for relative in sorted(relative_files):
        path = root / relative
        if not path.is_file():
            raise RuntimeError(f"Upstream source file is missing: {path}")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _verify_bundled_upstream(root: Path) -> tuple[str, str]:
    """Verify the immutable bundled source snapshot and return its identity."""
    commit_path = root / "UPSTREAM_COMMIT"
    manifest_path = root / "SOURCE_MANIFEST.sha256"
    if not commit_path.is_file() or not manifest_path.is_file():
        raise RuntimeError(
            "Bundled LifelongAgentBench provenance files are missing under "
            f"{root}"
        )

    commit = commit_path.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError(f"Invalid bundled upstream commit in {commit_path}")

    expected_hashes: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        checksum, separator, relative = raw_line.partition("  ")
        if (
            not separator
            or not re.fullmatch(r"[0-9a-f]{64}", checksum)
            or not relative
        ):
            raise RuntimeError(
                f"Invalid bundled source manifest line {line_number}: {raw_line!r}"
            )
        relative_path = Path(relative)
        if (
            relative_path.is_absolute()
            or ".." in relative_path.parts
            or not relative_path.parts
            or relative_path.parts[0] != "src"
            or relative in expected_hashes
        ):
            raise RuntimeError(
                f"Unsafe or duplicate bundled source path on line {line_number}: "
                f"{relative!r}"
            )
        expected_hashes[relative] = checksum

    actual_files = {
        path.relative_to(root).as_posix()
        for path in (root / "src").rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    }
    expected_files = set(expected_hashes)
    if actual_files != expected_files:
        missing = sorted(expected_files - actual_files)
        unexpected = sorted(actual_files - expected_files)
        raise RuntimeError(
            "Bundled LifelongAgentBench source file set does not match its manifest; "
            f"missing={missing}, unexpected={unexpected}"
        )

    for relative, expected_hash in sorted(expected_hashes.items()):
        actual_hash = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise RuntimeError(
                "Bundled LifelongAgentBench source hash mismatch for "
                f"{relative}: {actual_hash} != {expected_hash}"
            )
    return commit, _source_tree_sha256(root, list(expected_hashes))


def _verify_external_upstream(root: Path) -> tuple[str, str]:
    """Verify an optional clean external checkout used for development."""
    commit = _git_commit(root)
    status = subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "src",
        ],
        text=True,
    ).strip()
    if status:
        raise RuntimeError(
            "External LifelongAgentBench src tree must be clean for a formal run: "
            f"{root}"
        )
    listed = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "--", "src"], text=True
    )
    relative_files = sorted(line for line in listed.splitlines() if line)
    if not relative_files:
        raise RuntimeError(f"External LifelongAgentBench checkout has no tracked src: {root}")
    return commit, _source_tree_sha256(root, relative_files)


def _resolve_upstream_source(
    args: argparse.Namespace,
    dataset_config: Mapping[str, Any],
) -> tuple[Path, str, str, str]:
    """Resolve bundled source by default, with an explicit development override."""
    override_text = (
        args.lifelong_agent_bench_root
        or os.environ.get("LIFELONG_AGENT_BENCH_ROOT")
        or dataset_config.get("paths", {}).get("lifelong_agent_bench")
    )
    if override_text:
        root = Path(override_text).expanduser().resolve()
        commit, source_sha256 = _verify_external_upstream(root)
        source_mode = "external_checkout"
    else:
        root = BUNDLED_UPSTREAM_ROOT.resolve()
        commit, source_sha256 = _verify_bundled_upstream(root)
        source_mode = "bundled_snapshot"

    expected_commit = str(
        dataset_config["upstream"].get("expected_commit") or ""
    ).strip()
    if expected_commit and commit != expected_commit:
        raise RuntimeError(
            f"LifelongAgentBench commit mismatch: {commit} != {expected_commit}"
        )
    return root, commit, source_sha256, source_mode


def _config_fingerprint(config: Mapping[str, Any]) -> str:
    rendered = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _runtime_source_roots(agent_name: str) -> tuple[str, ...]:
    """Return auditable repo-relative source roots used by one agent config."""
    normalized = str(agent_name or "").lower()
    method_roots: list[str] = []

    direct_methods = (
        ("a_mem", "methods/a_mem"),
        ("cognee", "methods/cognee"),
        ("everos", "methods/everos"),
        ("letta", "methods/letta"),
        ("lightmem", "methods/lightmem"),
        ("mem0", "methods/mem0"),
        ("memagent", "methods/memagent"),
        ("memochat", "methods/memochat"),
        ("memoryos", "methods/memoryos"),
        ("memtree", "methods/memtree"),
        ("simplemem", "methods/simplemem"),
    )
    for marker, root in direct_methods:
        if marker in normalized:
            method_roots.append(root)
    if "zep_local" in normalized:
        method_roots.append("methods/zep_local")
    elif "zep" in normalized:
        method_roots.append("methods/zep")
    if "memos" in normalized and "memoryos" not in normalized:
        method_roots.append("methods/MemOS")

    # Agent names such as Structure_rag_mem0 are memory-system configs, not
    # generic RAG baselines. Only resolve a RAG implementation when no memory
    # method above matched.
    if not method_roots and "rag" in normalized:
        rag_methods = (
            ("graph_rag", "methods/graph_rag"),
            ("hippo_rag", "methods/hipporag"),
            ("memo_rag", "methods/memorag"),
            ("rag_contriever", "methods/embedding_rag"),
            ("rag_qwen", "methods/embedding_rag"),
            ("rag_raptor", "methods/raptor"),
            ("rag_text_embedding", "methods/embedding_rag"),
            ("self_rag", "methods/self_rag"),
        )
        for marker, root in rag_methods:
            if marker in normalized:
                method_roots.append(root)
        if not method_roots and "rag_bm25" not in normalized:
            # Unknown generic RAG labels are fingerprinted conservatively. This
            # affects resume validation only and does not change dispatch.
            method_roots.extend(root for _, root in rag_methods)

    return tuple(dict.fromkeys((*COMMON_RUNTIME_SOURCE_ROOTS, *method_roots)))


def _filesystem_runtime_source_files(source_roots: tuple[str, ...]) -> list[str]:
    """List runtime source files when Git metadata is unavailable."""
    relative_files: set[str] = set()
    for root in source_roots:
        path = REPO_ROOT / root
        if path.is_file():
            candidates = (path,)
        elif path.is_dir():
            candidates = path.rglob("*")
        else:
            continue
        for candidate in candidates:
            if (
                not candidate.is_file()
                or "__pycache__" in candidate.parts
                or candidate.suffix.lower() not in SOURCE_FINGERPRINT_SUFFIXES
            ):
                continue
            relative_files.add(candidate.relative_to(REPO_ROOT).as_posix())
    return sorted(relative_files)


def _integration_fingerprint(source_roots: tuple[str, ...]) -> str:
    """Hash runtime sources in either a Git checkout or a source archive."""
    digest = hashlib.sha256()
    for root in source_roots:
        digest.update(b"root\0")
        digest.update(root.encode("utf-8"))
        digest.update(b"\0")

    if (REPO_ROOT / ".git").exists():
        listed = subprocess.check_output(
            [
                "git",
                "-C",
                str(REPO_ROOT),
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "--",
                *source_roots,
            ],
            text=True,
        )
        relative_files = sorted(set(line for line in listed.splitlines() if line))
    else:
        relative_files = _filesystem_runtime_source_files(source_roots)
    for relative in relative_files:
        path = REPO_ROOT / relative
        if not path.is_file() or path.suffix.lower() not in SOURCE_FINGERPRINT_SUFFIXES:
            continue
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _repo_relative_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def _safe_label(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-_.") or "agent"


def _validate_output_target_before_write(
    *,
    output_dir: Path,
    writer: ResultWriter,
    manifest: Mapping[str, Any],
    total_expected: int,
    resume: bool,
    preflight_only: bool,
) -> list[dict[str, Any]]:
    """Reject unsafe output targets without creating or changing any file."""
    if resume and preflight_only:
        raise ValueError("--resume and --preflight-only cannot be used together")
    if output_dir.exists() and not output_dir.is_dir():
        raise RuntimeError(f"Output path is not a directory: {output_dir}")
    names = (
        {path.name for path in output_dir.iterdir()} if output_dir.exists() else set()
    )
    if not names:
        return []
    if preflight_only:
        raise RuntimeError(
            "Preflight requires a new or empty output directory; refusing to modify "
            f"existing contents in {output_dir}"
        )
    if not resume:
        raise RuntimeError(
            "Output directory is not empty; pass --resume for the exact same run "
            f"or select a new directory: {output_dir}"
        )
    unexpected = sorted(names - RUN_OUTPUT_NAMES)
    if unexpected:
        raise RuntimeError(
            "Resume output contains unexpected files; refusing to modify it: "
            + ", ".join(unexpected)
        )
    if not writer.manifest_path.exists():
        raise RuntimeError(
            "Non-empty resume output has no run_manifest.json; refusing unsafe adoption"
        )
    writer.write_or_validate_manifest(manifest)
    records = writer.records()
    if writer.summary_path.exists() and not writer.predictions_path.exists():
        raise RuntimeError("Resume output has summary.json but no predictions.jsonl")
    writer.validate_contiguous_prefix(total_expected)
    return records


def _lossless_memory_chunks(
    text: str,
    *,
    chunk_size: int,
    encoding_name: str,
) -> list[str]:
    """Split prior sessions by tokens while preserving their exact concatenation."""
    if not text:
        return []
    if chunk_size < 1:
        raise ValueError("DB-Bench chunk_size must be positive")
    import tiktoken

    try:
        encoding = tiktoken.get_encoding(encoding_name)
        tokens = encoding.encode(text, disallowed_special=())
        chunks = [
            encoding.decode(tokens[offset : offset + chunk_size])
            for offset in range(0, len(tokens), chunk_size)
        ]
        if "".join(chunks) != text:
            raise UnicodeError("token-boundary decoding was not lossless")
    except Exception as exc:
        LOGGER.warning(
            "Tokenizer encoding %s is unavailable or non-lossless; using "
            "conservative UTF-8 chunks: %s",
            encoding_name,
            exc,
        )
        chunks = []
        current: list[str] = []
        current_bytes = 0
        for character in text:
            character_bytes = len(character.encode("utf-8"))
            if current and current_bytes + character_bytes > chunk_size:
                chunks.append("".join(current))
                current = []
                current_bytes = 0
            current.append(character)
            current_bytes += character_bytes
        if current:
            chunks.append("".join(current))
    if "".join(chunks) != text:
        raise RuntimeError("Lossless DB-Bench history chunking invariant failed")
    return chunks


def _summary_metadata(
    *,
    agent_config: Mapping[str, Any],
    dataset_config: Mapping[str, Any],
    manifest: Mapping[str, Any],
    operation_totals: Counter[str],
) -> dict[str, Any]:
    evaluation = dataset_config["evaluation"]
    container = dataset_config["container"]
    return {
        "benchmark": "LifelongAgentBench/DB-Bench",
        "primary_metric": "official_task_success_rate",
        "agent_name": agent_config["agent_name"],
        "model": agent_config["model"],
        "max_round": int(evaluation["max_round"]),
        "previous_sample_strategy": "official_correct_completed_fifo",
        "previous_sample_utilized_count": int(
            evaluation["previous_sample_utilized_count"]
        ),
        "mysql_image": container["mysql_image"],
        "container_policy": "official_sql_semantics_localhost_nonprivileged_limited",
        "operation_totals": dict(operation_totals),
        "dataset_sha256": manifest["dataset_sha256"],
        "lifelong_agent_bench_commit": manifest["lifelong_agent_bench_commit"],
        "lifelong_agent_bench_source_mode": manifest[
            "lifelong_agent_bench_source_mode"
        ],
        "lifelong_agent_bench_source_sha256": manifest[
            "lifelong_agent_bench_source_sha256"
        ],
        "memorydata_commit": manifest["memorydata_commit"],
        "integration_sha256": manifest["integration_sha256"],
        "config_sha256": manifest["config_sha256"],
    }


def _rebuild_summary_from_predictions(
    *,
    writer: ResultWriter,
    total_expected: int,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Atomically rebuild the derived summary from canonical predictions."""
    summary = aggregate_summary(
        writer.records(),
        total_expected=total_expected,
        metadata=metadata,
    )
    writer.write_summary(summary)
    return summary


def _release_task(task: Any) -> None:
    """Release the official task and defensively remove its container once."""
    task.release()
    container = getattr(task, "container", None)
    if container is not None and not getattr(container, "deleted", False):
        container.delete()


def main() -> int:
    args = parse_args()
    agent_config_path = Path(args.agent_config).expanduser().resolve()
    dataset_config_path = Path(args.dataset_config).expanduser().resolve()
    agent_config = _load_config(agent_config_path)
    dataset_config = _load_config(dataset_config_path)
    _require_optional_dependencies()

    configured_output_root = (
        dataset_config["paths"].get("default_output_root")
        or "results/lifelongagentbench/db_bench"
    )
    if args.output_dir:
        output_dir = _repo_relative_path(args.output_dir)
    else:
        effective_output_root = rebase_legacy_artifact_path(
            configured_output_root,
            args.artifact_root,
        )
        output_dir = _repo_relative_path(
            Path(effective_output_root) / _safe_label(agent_config["agent_name"])
        )
    state_namespace = hashlib.sha256(str(output_dir).encode("utf-8")).hexdigest()[:12]

    (
        upstream_root,
        upstream_commit,
        upstream_source_sha256,
        upstream_source_mode,
    ) = _resolve_upstream_source(args, dataset_config)

    data_file_text = args.data_file or dataset_config["paths"].get("data_file")
    if data_file_text:
        entries = load_validated_entries(data_file=_repo_relative_path(data_file_text))
    else:
        dataset_dir = _repo_relative_path(
            args.dataset_dir
            or dataset_config["paths"].get("dataset_dir")
            or REPO_ROOT / "datasets" / "LifelongAgentBench" / "datasets" / "db_bench"
        )
        entries = load_validated_entries(dataset_dir=dataset_dir)
    requested_samples = (
        args.max_samples
        if args.max_samples is not None
        else dataset_config.get("max_test_samples")
    )
    selected_indices = select_prefix(
        entries,
        int(requested_samples) if requested_samples is not None else None,
    )
    operation_totals = Counter(
        entries[index]["answer_info"]["sql"].split(None, 1)[0].upper()
        for index in selected_indices
    )

    immutable_config = {
        "agent_config": agent_config,
        "dataset_config": dataset_config,
    }
    runtime_source_roots = _runtime_source_roots(agent_config["agent_name"])
    manifest = {
        "schema_version": 4,
        "benchmark": "LifelongAgentBench/DB-Bench",
        "agent_name": agent_config["agent_name"],
        "model": agent_config["model"],
        "selected_indices": selected_indices,
        "state_namespace": state_namespace,
        "dataset_sha256": dataset_sha256(entries),
        "dataset_count": len(entries),
        "lifelong_agent_bench_commit": upstream_commit,
        "lifelong_agent_bench_source_mode": upstream_source_mode,
        "lifelong_agent_bench_source_sha256": upstream_source_sha256,
        "memorydata_commit": _memorydata_revision(REPO_ROOT),
        "integration_sha256": _integration_fingerprint(runtime_source_roots),
        "runtime_source_roots": list(runtime_source_roots),
        "config_sha256": _config_fingerprint(immutable_config),
    }
    writer = ResultWriter(output_dir)
    existing_records = _validate_output_target_before_write(
        output_dir=output_dir,
        writer=writer,
        manifest=manifest,
        total_expected=len(selected_indices),
        resume=args.resume,
        preflight_only=args.preflight_only,
    )
    metadata = _summary_metadata(
        agent_config=agent_config,
        dataset_config=dataset_config,
        manifest=manifest,
        operation_totals=operation_totals,
    )
    if writer.predictions_path.exists():
        _rebuild_summary_from_predictions(
            writer=writer,
            total_expected=len(selected_indices),
            metadata=metadata,
        )
    if (
        existing_records
        and len(existing_records) == len(selected_indices)
        and all(row.get("run_status") == "completed" for row in existing_records)
    ):
        print(
            "All selected DB-Bench samples are already completed; "
            "summary rebuilt from predictions and no samples rerun"
        )
        return 0

    import docker

    docker_client = docker.from_env()
    docker_client.ping()

    from benchmark.lifelongagentbench.db_bench.bridge import (
        build_agent,
        build_task_and_callback,
        configure_upstream_import,
        create_prompt_factory_file,
        import_upstream_symbols,
        parse_model_actions,
        replay_previous_sessions,
        run_original_session,
        session_is_completed,
        task_success,
    )

    configure_upstream_import(upstream_root)
    symbols = import_upstream_symbols()
    environment = {
        "python": sys.version,
        "agent_config_path": str(agent_config_path),
        "dataset_config_path": str(dataset_config_path),
        "provider": agent_config.get("provider"),
        "base_url": agent_config.get("base_url"),
        "docker_version": docker_client.version().get("Version"),
        **manifest,
    }
    if not args.preflight_only:
        writer.write_or_validate_manifest(manifest)
        writer.initialize()
    _setup_logging(output_dir)
    environment_path = output_dir / "environment.json"
    if not environment_path.exists():
        with environment_path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(environment, indent=2, ensure_ascii=False) + "\n")
    if args.preflight_only:
        LOGGER.info("Preflight succeeded; no DB-Bench container or agent was started")
        return 0

    writer.validate_contiguous_prefix(len(selected_indices))
    prepared_path = output_dir / "dbbench_entry_dict.json"
    materialize_official_json(entries, prepared_path)
    prompt_path, original_prompt = create_prompt_factory_file(
        output_dir / "dbbench_chat_history_items.json", symbols
    )
    evaluation = dataset_config["evaluation"]
    container_config = dataset_config["container"]
    task, callback = build_task_and_callback(
        symbols=symbols,
        dataset_json_path=prepared_path,
        prompt_factory_path=prompt_path,
        original_first_user_prompt=original_prompt,
        max_round=int(evaluation["max_round"]),
        mysql_image=str(container_config["mysql_image"]),
        previous_sample_utilized_count=int(
            evaluation["previous_sample_utilized_count"]
        ),
        bind_host=str(container_config.get("bind_host") or "127.0.0.1"),
        mem_limit=container_config.get("mem_limit"),
        nano_cpus=container_config.get("nano_cpus"),
    )

    try:
        effective_agent_config = dict(agent_config)
        effective_agent_config["artifact_root"] = str(output_dir / "artifacts")
        effective_agent_config["output_dir"] = str(output_dir / "method_outputs")
        effective_dataset_config = dict(dataset_config)
        effective_dataset_config["sub_dataset"] = f"db_bench_{state_namespace}"
        from benchmark.memoryagentbench.prompts.benchmark_templates import get_template

        effective_agent_config.setdefault(
            "memory_answer_prompt",
            get_template(
                effective_dataset_config["sub_dataset"],
                "memory_answer",
                effective_agent_config["agent_name"],
            ),
        )

        def initialize_sample(prior_memory: str, sample_index: int) -> Any:
            from utils.initialization import (
                generate_agent_save_folder,
                initialize_and_memorize_agent,
            )

            chunk_size = int(
                effective_agent_config.get(
                    "agent_chunk_size", effective_dataset_config["chunk_size"]
                )
            )
            context_chunks = _lossless_memory_chunks(
                prior_memory,
                chunk_size=chunk_size,
                encoding_name=str(
                    effective_agent_config.get("tokenizer_encoding") or "cl100k_base"
                ),
            )
            agent_save_folder = generate_agent_save_folder(
                effective_agent_config,
                effective_dataset_config,
                sample_index,
            )
            wrapper, _ = initialize_and_memorize_agent(
                effective_agent_config,
                effective_dataset_config,
                agent_save_folder,
                context_chunks,
                sample_index,
                len(selected_indices),
                force_rebuild=True,
            )
            return wrapper

        agent = build_agent(
            symbols,
            original_first_prompt=original_prompt,
            initialize_agent=initialize_sample,
        )
    except BaseException:
        _release_task(task)
        raise
    try:
        for sample_index in selected_indices:
            current_records = writer.records()
            existing = next(
                (
                    row
                    for row in current_records
                    if int(row["sample_index"]) == sample_index
                ),
                None,
            )
            if existing and existing.get("run_status") == "completed":
                continue
            prior_records = [
                row
                for row in current_records
                if int(row["sample_index"]) < sample_index
                and row.get("lifelong_session")
            ]
            prior_sessions = [
                symbols["Session"].model_validate(row["lifelong_session"])
                for row in prior_records
            ]
            replay_previous_sessions(
                symbols=symbols,
                callback=callback,
                task=task,
                agent=agent,
                sessions=prior_sessions,
            )
            agent.begin_sample(sample_index)
            try:
                session = run_original_session(
                    symbols=symbols,
                    task=task,
                    callback=callback,
                    agent=agent,
                    sample_index=sample_index,
                    prior_sessions=prior_sessions,
                )
            except Exception as exc:
                writer.append_error(
                    {
                        "sample_index": sample_index,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "agent_error": agent.last_error,
                    }
                )
                raise
            outputs = agent.model_outputs()
            predicted_sql, final_answer, format_valid, parsed_actions = (
                parse_model_actions(symbols, outputs)
            )
            gold_sql = entries[sample_index]["answer_info"]["sql"]
            completed = session_is_completed(symbols, session)
            record = {
                "sample_index": sample_index,
                "operation_type": gold_sql.split(None, 1)[0].upper(),
                "predicted_sql_list": predicted_sql,
                "final_answer": final_answer,
                "sql_exact_match": sql_exact_match(predicted_sql, gold_sql),
                "task_success": task_success(symbols, session),
                "sample_status": str(session.sample_status),
                "run_status": "completed" if completed else "failed",
                "finish_reason": session.finish_reason,
                "format_valid": format_valid,
                "inference_count": len(outputs),
                "api_call_count": agent.api_call_count,
                "input_tokens": agent.input_tokens,
                "output_tokens": agent.output_tokens,
                "latency_seconds": agent.latency_seconds,
                "model_outputs": outputs,
                "parsed_actions": parsed_actions,
                "runner_traces": agent.trace_dicts(),
                "lifelong_evaluation_outcome": str(session.evaluation_record.outcome),
                "lifelong_session": session.model_dump(mode="json"),
            }
            writer.upsert_prediction(record)
            _rebuild_summary_from_predictions(
                writer=writer,
                total_expected=len(selected_indices),
                metadata=metadata,
            )
            LOGGER.info(
                "sample=%d status=%s TSR=%s EM=%s",
                sample_index,
                record["sample_status"],
                record["task_success"],
                record["sql_exact_match"],
            )
            if not completed:
                raise RuntimeError(
                    f"Sample {sample_index} ended with retryable infrastructure status "
                    f"{session.sample_status}; stopping to preserve lifelong history. "
                    "Fix the cause and resume this same output directory."
                )
    finally:
        _release_task(task)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
