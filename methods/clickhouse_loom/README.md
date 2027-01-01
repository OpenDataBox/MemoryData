# ClickHouse Loom

[ClickHouse Loom](https://github.com/ClickHouse/loom) is an open-source (Apache-2.0) context plane for coding agents. It links shared memory, a code graph and docs on one self-hosted ClickHouse server, and its lessons follow your code and get flagged when that code changes.

This preset stores each benchmark chunk as written, including the LoCoMo metadata used to score retrieval recall. MemoryData's configured chat model answers each question from the retrieved chunks. LoCoMo is the starting benchmark. The interactive DB-Bench runner is not supported by this preset.

## Start a server

Use either of the following deployments. Both serve the same API on port 7777 by default.

### ClickHouse Loom Lite

For a single user, without Docker, use Python 3.12 or 3.13 on a machine with at least 4 GiB of memory:

```bash
uvx --python 3.13 clickhouse-loom-lite==1.5.0
```

Or install it with pipx:

```bash
pipx install --python 3.13 clickhouse-loom-lite==1.5.0
clickhouse-loom-lite
```

See the [ClickHouse Loom Lite guide](https://github.com/ClickHouse/loom/blob/v1.5.0/docs/use-cases/loom-lite.md) for supported platforms and settings.

### Docker

The Docker deployment runs the ClickHouse Loom server and a ClickHouse container:

```bash
curl -fsSL https://github.com/ClickHouse/loom/releases/download/v1.5.0/install.sh -o loom-install.sh && sh loom-install.sh && rm loom-install.sh
```

Follow the [quickstart](https://github.com/ClickHouse/loom/blob/v1.5.0/docs/getting-started/quickstart.md#fast-path-released-image-no-clone) or the [deployment guide](https://github.com/ClickHouse/loom/blob/v1.5.0/docs/operations/deployment.md) for other options.

## Run LoCoMo

From the MemoryData repository root, in the default MemoryData environment:

```bash
python -m pip install -r methods/clickhouse_loom/requirements.txt
export OPENAI_API_KEY=...

python main.py \
  --agent_config config/hybrid_clickhouse_loom.yaml \
  --dataset_config benchmark/locomo/config/Locomo_qa.yaml \
  --max_test_queries_ablation 1
```

Prepare the dataset as described in the [main README](../../README.md#step-3-prepare-datasets). Set `model` and `base_url` in [`config/hybrid_clickhouse_loom.yaml`](../../config/hybrid_clickhouse_loom.yaml) for the chat service that generates answers. Remove `--max_test_queries_ablation 1` to run all configured questions.

## Connection settings

The adapter uses the [ClickHouse Loom Python SDK](https://github.com/ClickHouse/loom/blob/v1.5.0/docs/reference/python-sdk.md) by default. To call the HTTP API directly, set `clickhouse_loom_transport: http` in the preset. This mode only needs `httpx`, which is already in MemoryData's default dependencies.

| Setting | Description |
| --- | --- |
| `clickhouse_loom_base_url` | Server address, default `http://127.0.0.1:7777`. `LOOM_BASE_URL` overrides it. |
| `clickhouse_loom_api_key_env` | Name of the environment variable holding the server token, default `LOOM_API_KEY`. A single-user local server needs no token. On a server with sign-in, set a token that can write to and read the benchmark namespaces, or use a saved SDK login in SDK mode. |
| `clickhouse_loom_org` | Organization, default `dev`. `LOOM_ORG` overrides it. |
| `clickhouse_loom_namespace_prefix` | Prefix for generated namespaces, default `memorydata`. |
| `retrieve_num` | Number of chunks retrieved per question, default 10. |
| `clickhouse_loom_search_mode` | Search mode, default `rrf`, which combines retrieval results. Also accepts `semantic` and `lexical`, among others. |

## Resuming and rebuilding

Each context gets its own namespace, and searches are limited to that namespace. After all chunks are stored, the adapter saves the namespace and chunk mapping in the context's agent directory. Running again with the same artifact directory reuses that state.

Use `--force` to rebuild. The adapter then creates a new namespace for the rebuilt context. Previous namespaces remain on the ClickHouse Loom server and can be removed there if they are no longer needed. If storing the chunks fails before completion, the next run also starts a new namespace.
