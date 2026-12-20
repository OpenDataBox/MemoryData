# LifelongAgentBench DB-Bench

DB-Bench evaluates how an agent uses experience from earlier database tasks to solve later ones. The agent interacts with MySQL over multiple rounds, using the result of each action to decide what to do next. The primary metric is task success, determined by the official environment. Strict SQL exact match is a separate diagnostic.

MemoryData uses the same `AgentWrapper` for every method. Choose the memory system with `--agent_config` when calling `main.py` or `--agent-config` when calling the DB-Bench runner directly.

## Data and task protocol

The [reference data snapshot](https://huggingface.co/datasets/csyq/LifelongAgentBench/tree/75054b60177d4dcddb93b984413ff799b0a1fdbc/db_bench)
contains 500 train tasks in sample order (0–499). Extracting `MemoryData-Evaluation.zip` places these tasks at the default path. The [dataset guide](../../README.md#db-bench) also provides the pinned upstream download. The task code has its own revision below.

The official callback selects correctly completed sessions from earlier tasks in FIFO order. MemoryData writes the selected history to memory once per task. On every round, the agent receives the fixed task instructions and the current sequence of actions and observations. Its response goes unchanged to the official action parser.

The official task manages the MySQL session, checks query results for SELECT statements and compares MD5 hashes of the resulting table state for data modifications.

To use local data, set `paths.data_file` to an official JSON mapping or `paths.dataset_dir` to a Hugging Face `save_to_disk` directory. If both are set, `paths.data_file` takes precedence. If the selected path is missing, the runner loads the official `db_bench` split from `csyq/LifelongAgentBench`. An invalid local copy raises an error. All three sources use the same normalization and evaluation protocol.

## Environment and setup

Use Linux with Python 3.11 or newer and a local Docker daemon. Follow the [environment setup](../../../README.md#step-1-create-the-environment) for your chosen method. The default MemoryData environment includes the DB-Bench dependencies. If you are setting up the default dependencies manually, run the following command from the repository root.

```bash
pip install -r requirements.txt
```

For MemOS, create the dedicated environment with `conda env create -f environment-memos.yml` and activate it with `conda activate memorydata-memos`. For MemoRAG, follow the GPU setup in the same guide.

Update the selected MemoryData agent YAML so its model names, endpoint URLs,
tokenizer paths, and API-key environment variables match your environment.

The wrapper binds the MySQL container to a random host port on `127.0.0.1`, disables privileged mode and applies the configured CPU and memory limits. The task retains the upstream database root account inside the container. Use a trusted local Docker daemon.

### Check the environment

Use `--preflight-only` with a fresh output directory to check dependencies, data and Docker without starting an agent or a MySQL container.

```bash
python -m benchmark.lifelongagentbench.db_bench.run \
  --agent-config config/reference_simple_rag_bm25.yaml \
  --dataset-config benchmark/lifelongagentbench/db_bench/config/DBBench.yaml \
  --output-dir /tmp/dbbench-preflight \
  --max-samples 1 \
  --preflight-only
```

## Run and resume an evaluation

The following example runs the first task with BM25 RAG. To evaluate all 500 tasks with the default dataset configuration, omit `--max_test_queries_ablation 1` and choose a new `--artifact_root`. The runner checks the selected task range and will reject a full run in the one-task output directory.

```bash
python main.py \
  --agent_config config/reference_simple_rag_bm25.yaml \
  --dataset_config benchmark/lifelongagentbench/db_bench/config/DBBench.yaml \
  --max_test_queries_ablation 1 \
  --artifact_root /path/to/new/artifact-root
```

`main.py` identifies DB-Bench from the dataset YAML and launches the runner in a separate process to isolate the pinned upstream `src` package from method dependencies. Each run starts at sample 0 and processes a contiguous sequence of tasks. Use a new or empty directory for a new run so its history, method state and results stay together.

To resume an interrupted run, repeat the original `main.py` command. It passes `--resume` to the runner, which checks that the dataset, selected indices, upstream commit, integration files, configs and existing result prefix match. If the last task failed, the runner retries it before moving on.

DB-Bench rejects `--force`, `--retry_failed_queries` and `--chunk_size_ablation`. To change the chunk size, set `chunk_size` in the dataset YAML and start a new run under a fresh `--artifact_root`.

## Verify results

To recompute a completed summary, pass the run directory containing `run_manifest.json` to the verifier.

```bash
python -m evaluation.lifelongagentbench.verify_db_bench \
  --output-dir /path/to/output --write-verified
```

`evaluation/lifelongagentbench/eval_db_bench.py` is a separate offline
diagnostic for SELECT answers or DML table-state MD5 values already observed by
an external execution pipeline. It does not execute predicted DML SQL and must
not be used as a substitute for the official interactive task-success metric.

## Task code and version checks

MemoryData bundles the unmodified upstream `src/` snapshot at commit `d6f19b42eb358d9150379f0c68c2985c5a867520` under `benchmark/lifelongagentbench/source/`. Normal runs need no external checkout or source-path environment variable. Before each run, the integration checks the snapshot against `UPSTREAM_COMMIT` and the complete `SOURCE_MANIFEST.sha256`.

For Git checkouts, the run manifest records the MemoryData commit. For source archives without `.git` metadata, it records `memorydata_commit: source_archive` and computes the integration fingerprint from the relevant runtime source files. The upstream snapshot commit and full source hash remain the same in both cases.

For development comparisons, you can point the lower-level runner to a clean checkout at the pinned commit using `--lifelong-agent-bench-root` or `LIFELONG_AGENT_BENCH_ROOT`.
