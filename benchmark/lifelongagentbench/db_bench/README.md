# LifelongAgentBench DB-Bench

This integration runs the pinned official interactive DB-Bench task through
MemoryData's shared `AgentWrapper`. It does not contain method-specific
drivers: the selected memory system comes entirely from `--agent-config`.

The upstream action parser, MySQL observations, multi-round session lifecycle,
SELECT validator, DML table-state MD5 check, and correct-completed FIFO
previous-sample callback remain authoritative. Previous sessions selected by
the official callback are memorized once for the current sample; the fixed task
instructions and full current action/observation trajectory remain the live
query on every round. Agent output is passed to the official parser unchanged.

Use Python 3.11 or newer on Linux with a local Docker daemon.
MemoryData bundles the unmodified official `src/`
snapshot at commit `d6f19b42eb358d9150379f0c68c2985c5a867520` under
`benchmark/lifelongagentbench/source/`; no external checkout or source-path
environment variable is required. DB-Bench's Python dependencies are part of
the normal MemoryData environment:

```bash
pip install -r requirements.txt
```

When the selected method is MemOS, create and activate its compatible
environment with `conda env create -f environment-memos.yml` instead.

The bundled snapshot is verified against `UPSTREAM_COMMIT` and the complete
`SOURCE_MANIFEST.sha256` before every run.

Git checkouts record the exact MemoryData commit in each run manifest. Source
archives without `.git` metadata are also supported: they record
`memorydata_commit: source_archive` and compute the integration fingerprint
directly from the bounded runtime source roots. The upstream snapshot commit and
full source hash remain identical in both modes.

Update the selected MemoryData agent YAML so its model names, endpoint URLs,
tokenizer paths, and API-key environment variables match your environment.

Run DB-Bench through the same public entry point as the other benchmarks:

```bash
python main.py \
  --agent_config config/reference_simple_rag_bm25.yaml \
  --dataset_config benchmark/lifelongagentbench/db_bench/config/DBBench.yaml \
  --max_test_queries_ablation 1 \
  --artifact_root /path/to/new/artifact-root
```

`main.py` identifies DB-Bench from the dataset YAML and delegates it to an
isolated process so the pinned upstream `src` package cannot conflict with
vendored method packages. It strictly resumes an existing matching run;
`--force`, `--retry_failed_queries`, and `--chunk_size_ablation` are
intentionally rejected for DB-Bench. Strict ordered resume already retries its
failed tail sample without rewriting any later lifelong history. Choose a new
`--artifact_root` for a clean run, and set `chunk_size` in the dataset YAML
when that controlled setting must change.

For a dependency/data/Docker preflight, use the lower-level runner with a new
output directory:

```bash
python -m benchmark.lifelongagentbench.db_bench.run \
  --agent-config config/reference_simple_rag_bm25.yaml \
  --dataset-config benchmark/lifelongagentbench/db_bench/config/DBBench.yaml \
  --output-dir /tmp/dbbench-preflight \
  --max-samples 1 \
  --preflight-only
```

Any normal MemoryData agent config can be substituted. Formal runs always
select a contiguous prefix beginning with sample 0. The lower-level runner's
`--resume` is accepted only when the dataset, selected indices, upstream
commit, integration files, configs, and existing result prefix match exactly.
For development comparisons only, the lower-level runner still accepts a clean
checkout at the pinned commit through `--lifelong-agent-bench-root` or
`LIFELONG_AGENT_BENCH_ROOT`; this explicit override is not needed for normal
runs.

The runner prefers `paths.data_file` when set, then `paths.dataset_dir`. If the
selected local path is absent, it loads the official `db_bench` split from
`csyq/LifelongAgentBench`; an existing but invalid local copy fails instead of
silently changing sources. For offline use, materialize the dataset as the
official JSON mapping and set `paths.data_file`, or keep its HuggingFace
`save_to_disk` form at `paths.dataset_dir`. The interactive task consumes the
same normalized entries in every case, so this choice does not change task or
evaluation semantics.

Recompute a completed summary independently:

```bash
python -m evaluation.lifelongagentbench.verify_db_bench \
  --output-dir /path/to/output --write-verified
```

`evaluation/lifelongagentbench/eval_db_bench.py` is a separate offline
diagnostic for SELECT answers or DML table-state MD5 values already observed by
an external execution pipeline. It does not execute predicted DML SQL and must
not be used as a substitute for the official interactive task-success metric.

Every new run requires a new or empty output directory. Method state is isolated
under that run directory, so existing benchmark results are never adopted or
overwritten accidentally. Primary accuracy is official environment-backed task
success; strict SQL exact match is diagnostic only.

The MySQL task keeps the official container database-root semantics. The local
wrapper binds its random host port to `127.0.0.1`, disables privileged mode, and
applies the configured CPU and memory limits. Do not use an untrusted shared
Docker daemon.
