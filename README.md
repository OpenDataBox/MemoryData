<div align="center">
  <h1><img src="./Memory.png" alt="MemoryData logo" width="96" align="middle" />&nbsp;MemoryData</h1>
  <p><b>A Unified Memory Benchmark Suite for Memory-Augmented Agents</b></p>
  <p><i>“One suite. Five workloads. Twenty-two method presets. Consistent execution interfaces.”</i></p>
</div>

<div align="center">

  [![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
  ![Methods](https://img.shields.io/badge/Methods-23%20Presets-7C3AED?style=flat-square)
  ![Workloads](https://img.shields.io/badge/Benchmark-5%20Workloads-F97316?style=flat-square)
  ![Platform](https://img.shields.io/badge/Platform-Linux-00D4FF?style=flat-square&logo=linux&logoColor=white)
  ![Taxonomy](https://img.shields.io/badge/Taxonomy-Reference·Sequential·Topological·Hybrid-16A34A?style=flat-square)

</div>

<br/>

<div align="center">
  <b>English</b> &nbsp;|&nbsp; <a href="./README_ZH.md">简体中文</a>
</div>

<br/>

<div align="center">
  <a href="#-introduction">Introduction</a> &nbsp;•&nbsp;
  <a href="#-features">Features</a> &nbsp;•&nbsp;
  <a href="#-quick-start">Quick Start</a> &nbsp;•&nbsp;
  <a href="#-repository-layout">Layout</a> &nbsp;•&nbsp;
  <a href="#-method-overview">Methods</a> &nbsp;•&nbsp;
  <a href="#-benchmark-overview">Benchmarks</a> &nbsp;•&nbsp;
  <a href="#-configuration-conventions">Config</a> &nbsp;•&nbsp;
  <a href="#-output-artifacts">Artifacts</a> &nbsp;•&nbsp;
  <a href="#-faq">FAQ</a> &nbsp;•&nbsp;
  <a href="#-citation">Citation</a>
</div>

<br/>

<div align="left">
  <img src="./MemoryData_overview.png" alt="MemoryData main results" width="920" />
  <br/>
  <sub>Figure 6 (RQ1) compares 12 memory systems and two reference baselines on <b>LongMemEval</b>, <b>LoCoMo</b> and <b>DB-Bench</b>. Bars show the mean of three independent runs, with error bars spanning one sample standard deviation on either side of the mean.</sub>
</div>

<br/>

> 📣 **Get involved**
> - 📝 **Further reading** — [Awesome Agent Memory](https://github.com/OpenDataBox/awesome-agent-memory) collects research on memory for AI agents.
> - 🚧 **Project updates** — We continue to add memory methods and evaluation datasets.
> - ⭐ **Contributing** — Open an [issue](../../issues) to report a problem or suggest a feature, or submit a [pull request](../../pulls) with code or documentation changes.



## ✨ Introduction

**MemoryData is an open-source benchmark suite for memory systems in LLM agents.** It helps researchers and developers assess trade-offs between task performance and the cost of reading and writing memory across workloads such as long-dialogue question answering, cross-session reasoning and multi-turn database operations.

**End-to-end evaluation** supports [five workloads](#-benchmark-overview) and [23 method presets](#-method-overview) through a common interface. Methods and tasks are configured independently. On LoCoMo, for example, you can compare Long Context, Embedding RAG and GraphRAG using the same conversations, questions and scoring rules.

**Module-level analysis** uses [four controlled microbenchmarks](benchmark/README.md#microbenchmarks), one for each memory module. As conversation histories grow, (1) the representation and storage benchmark measures how well the system retains early evidence and how much storage it uses, while (2) the extraction benchmark measures extraction quality and write cost, (3) the retrieval and routing benchmark measures retrieval accuracy and latency as the index grows, and (4) the maintenance benchmark tests whether the agent can recall updated facts immediately after a revision and in later sessions.


## 📚 Features

<table>
<tr>

<td width="50%">

**🚀 Unified Launcher**<br/>
Use `main.py` for both batch question answering and DB-Bench’s interactive SQL tasks. Select the task and its protocol with `--dataset_config`.

</td>
<td width="50%">

**🧩 23 Method Presets**<br/>
Each YAML preset defines the models, endpoints and method parameters. Switch `--agent_config` to compare methods on the same task.

</td>
</tr>
<tr>
<td>

**📊 5 Evaluation Workloads**<br/>
LoCoMo, LongMemEval, MemoryAgentBench, LongBench-v2 and DB-Bench cover conversational memory, long-context reasoning and database operations.

</td>
<td>

**🗂 Methods by Architecture**<br/>
The [method overview](#-method-overview) lists presets and implementations for reference baselines, sequential context, structured topology and multi-paradigm hybrid architectures.

</td>
</tr>
<tr>
<td>

**📦 Structured Results**<br/>
MemoryData writes results to `results/` by default. Give each experiment its own `--artifact_root` to keep its results, saved agent state and retrieval caches together.

</td>
<td>

**🖥 Reproducible Linux Environments**<br/>
Twenty presets share the default Python 3.11 environment. MemOS and MemoRAG each have a dedicated Conda environment to isolate their dependencies.

</td>
</tr>
</table>


## 🕹 Quick Start

For a first run, use the default Long Context preset to answer one EventQA question from MemoryAgentBench. This checks that MemoryData can load the data, call the model and save the result. You will need Linux, Conda and an OpenAI-compatible chat endpoint. DB-Bench also requires a local Docker daemon to run MySQL.

### Step 1: Create the environment

From the repository root, follow the installation and verification steps for your chosen method. The EventQA example uses only the default `memorydata` environment. All three environments use Python 3.11, with separate environments for MemOS and MemoRAG to accommodate their dependencies.

| Conda environment | Methods | Environment file |
| --- | --- | --- |
| `memorydata` | All public presets except MemOS and MemoRAG | [`environment.yml`](environment.yml) |
| `memorydata-memos` | MemOS | [`environment-memos.yml`](environment-memos.yml) |
| `memorydata-memorag` | MemoRAG | [`environment-memorag.yml`](environment-memorag.yml) |

The default and MemoRAG environments share the dependencies listed in `requirements.txt`. For MemoRAG, use a machine with an NVIDIA GPU and a compatible driver, then install MInference after activating the environment as shown below.

**Default environment**

```bash
conda env create -f environment.yml
conda activate memorydata
python -m pip check
# Expected: No broken requirements found.
python -c "import torch, faiss; print(torch.__version__, faiss.__version__)"
# Expected: 2.13.0+cu129 1.12.0
```

**MemOS environment**

```bash
conda env create -f environment-memos.yml
conda activate memorydata-memos
python -m pip check
# Expected: No broken requirements found.
python -c "import torch, openai, transformers; print(torch.__version__, openai.__version__, transformers.__version__)"
# Expected: 2.13.0+cu129 1.109.1 4.57.6
```

**MemoRAG environment**

```bash
conda env create -f environment-memorag.yml
conda activate memorydata-memorag
CUDA_HOME="$CONDA_PREFIX" uv pip install --no-build-isolation-package minference minference==0.1.6.0
python -m pip check
# Expected: No broken requirements found.
python -c "import torch, faiss, minference; print(torch.__version__, torch.cuda.is_available(), faiss.__version__, minference.__version__)"
# Expected on a supported GPU host: 2.13.0+cu129 True 1.9.0 0.1.6.0
```

### Step 2: Configure model endpoints and keys

For the EventQA example, open `config/reference_long_context_agent.yaml` and set `model` and `base_url` to the model name and API endpoint supplied by your chat service. Keep `provider: openai_compatible` for an OpenAI-compatible endpoint, whether hosted or served locally with a tool such as vLLM.

When switching methods, check the preset for additional models and services. For example, if the agent and SimpleMem share a chat service, set `base_url` and `simplemem_base_url` to the same address. Configure its embedding service with `embedding_model` and `embedding_base_url`. See [Configuration Conventions](#-configuration-conventions) for other method-specific fields.

Store API keys in the environment variables named by the preset. Each `*_api_key_env` field in the YAML holds the variable name.

| Variable | Used by | Notes |
| --- | --- | --- |
| `OPENAI_API_KEY` | Most presets | Default key variable for chat and embedding calls |
| `OPENAI_API_BASE` | MemOS example environment | Refer to `methods/MemOS/config/.env.example` when using MemOS-specific setup |

### Step 3: Prepare datasets

**Default datasets.**  The EventQA example looks for a local copy of MemoryAgentBench and fetches the data from upstream if needed. For offline runs, prepare the inputs at the [default paths](benchmark/README.md#default-paths) for your workload.

**Reproducing an experiment.**  Download [`MemoryData-Evaluation.zip`](benchmark/README.md#evaluation-package) from [Zenodo](https://doi.org/10.5281/zenodo.25313024) and extract it at the repository root to obtain the inputs for all five workloads and four module-level microbenchmarks. The default task configurations read the packaged files at the paths below. The [benchmark guide](benchmark/README.md#evaluation-datasets) lists the upstream versions and explains how to run the full LoCoMo and LongBench-v2 datasets.

| Workload | Evaluation input | Local path | Experiment IDs |
| --- | --- | --- | --- |
| [LoCoMo](benchmark/README.md#locomo) | 600 questions across four categories and 10 conversations | `datasets/LoCoMo/locomo_600.json` | RQ1–RQ5 |
| [LongMemEval](benchmark/README.md#longmemeval) | LongMemEval-S cross-session QA task with 300 questions across 5 contexts (60 per context) | `datasets/MemoryAgentBench/eval_dataset_collection/` (inference)<br/>`datasets/LongMemEval/longmemeval_s_cleaned.json` (annotations) | RQ1, RQ3–RQ5 |
| [MemoryAgentBench](benchmark/README.md#memoryagentbench) | Memory tasks covering accurate retrieval, test-time learning and conflict resolution | `datasets/MemoryAgentBench/eval_dataset_collection/` | RQ1, RQ3–RQ5 |
| [LongBench-v2](benchmark/README.md#longbench-v2) | 150 multiple-choice questions stratified by domain, length and difficulty | `datasets/longBench/longbench_v2_150/` | RQ4, RQ5 |
| [DB-Bench](benchmark/README.md#db-bench) | 500 database tasks in their original order | `datasets/LifelongAgentBench/datasets/db_bench/` | RQ1 |

**LongMemEval-S annotations.**  RQ1 and RQ3–RQ5 use the same 300 LongMemEval-S questions from the `Accurate_Retrieval` split of MemoryAgentBench. For RQ1 judge scoring, RQ3 and RQ4 subgroup analyses, or rebuilding M4, use the question IDs to match these records to the [500 source questions and their session histories](benchmark/README.md#longmemeval-annotations).

**Microbenchmarks.**  The evaluation archive contains three self-contained JSONL files under `datasets/microbenchmarks/` for history growth (M1 and M2), retrieval scaling (M3) and revision tracking (M4). The [experiment index](benchmark/README.md#experiment-index) maps each file to the relevant figures and tables.

### Step 4: Run experiments

Each run pairs a method (`--agent_config`) with a task (`--dataset_config`). To run a different example, substitute the two paths from any row below into the command that follows. For DB-Bench, first check your Docker setup using the [DB-Bench guide](benchmark/lifelongagentbench/db_bench/README.md).

| Workload | Method (`--agent_config`) | Dataset (`--dataset_config`) |
| --- | --- | --- |
| LoCoMo | SimpleMem<br/>[`config/hybrid_simplemem.yaml`](config/hybrid_simplemem.yaml) | LoCoMo QA<br/>[`benchmark/locomo/config/Locomo_qa.yaml`](benchmark/locomo/config/Locomo_qa.yaml) |
| LongMemEval | Long Context<br/>[`config/reference_long_context_agent.yaml`](config/reference_long_context_agent.yaml) | LongMemEval-S<br/>[`benchmark/memoryagentbench/Accurate_Retrieval/config/LongMemEval/Longmemeval_s.yaml`](benchmark/memoryagentbench/Accurate_Retrieval/config/LongMemEval/Longmemeval_s.yaml) |
| MemoryAgentBench | Long Context<br/>[`config/reference_long_context_agent.yaml`](config/reference_long_context_agent.yaml) | EventQA<br/>[`benchmark/memoryagentbench/Accurate_Retrieval/config/EventQA/Eventqa_full.yaml`](benchmark/memoryagentbench/Accurate_Retrieval/config/EventQA/Eventqa_full.yaml) |
| LongBench-v2 | Embedding RAG<br/>[`config/reference_embedding_rag.yaml`](config/reference_embedding_rag.yaml) | LongBench-v2<br/>[`benchmark/longbench/config/LongBench_v2.yaml`](benchmark/longbench/config/LongBench_v2.yaml) |
| DB-Bench | BM25 RAG<br/>[`config/reference_simple_rag_bm25.yaml`](config/reference_simple_rag_bm25.yaml) | DB-Bench<br/>[`benchmark/lifelongagentbench/db_bench/config/DBBench.yaml`](benchmark/lifelongagentbench/db_bench/config/DBBench.yaml) |

Run the following command from the repository root to answer one EventQA question with Long Context. Inspect the [result file](#-output-artifacts) for the model response and scores. Omit `--max_test_queries_ablation 1` to evaluate the task as configured.

```bash
python main.py \
  --agent_config config/reference_long_context_agent.yaml \
  --dataset_config benchmark/memoryagentbench/Accurate_Retrieval/config/EventQA/Eventqa_full.yaml \
  --max_test_queries_ablation 1
```

## 🗂 Repository Layout

Run evaluations through `main.py`. Method presets live in `config/`, task configurations and data loaders in `benchmark/`, and local datasets in `datasets/` by default. Method implementations and adapters are in `methods/` and `utils/`, while `evaluation/` handles scoring and aggregation.

```text
project-root/
├── main.py                        # unified experiment entry point
├── config/                        # YAML presets for memory systems and reference baselines
├── benchmark/
│   ├── locomo/                    # LoCoMo QA configuration and JSON loader
│   ├── memoryagentbench/          # configurations and loaders for LongMemEval-S and other MemoryAgentBench tasks
│   ├── longbench/                 # LongBench-v2 configuration and loader
│   ├── lifelongagentbench/        # DB-Bench configuration and interactive runner
│   └── microbenchmarks/           # reader for controlled memory workloads
├── evaluation/
│   ├── eval_other_utils.py         # shared benchmark metrics and post-processing utilities
│   ├── result_aggregation.py       # result aggregation by task and category
│   ├── lifelongagentbench/         # DB-Bench aggregation and result verification
│   └── longmemeval/                # LongMemEval judge scoring and retrieval recall analysis
├── methods/                        # method implementations and adapters grouped by architecture
│   ├── embedding_rag/              # reference dense-retrieval baseline
│   ├── memagent/  mem0/  memochat/ # sequential context architectures
│   ├── a_mem/  cognee/  graph_rag/  hipporag/  memoryos/  memtree/  raptor/  zep/  zep_local/ # structured topology
│   └── everos/  clickhouse_loom/  letta/  lightmem/  memorag/  self_rag/  simplemem/  MemOS/ # multi-paradigm hybrid architectures
├── utils/                          # shared utilities and implementations of Long Context and BM25 RAG
├── requirements.txt               # method-organized default dependency manifest
├── environment.yml                # reproducible default Linux/CUDA environment
├── environment-memos.yml          # MemOS-compatible environment
└── environment-memorag.yml        # GPU environment and build dependencies for MemoRAG
```


## 🧠 Method Overview

Start with Long Context, Embedding RAG or BM25 RAG as a reference baseline. Then choose a memory system by how it organizes information — sequential context, structured topology or a hybrid of multiple approaches. The table lists all 23 presets in `config/` and their implementations.

| Category | Method | Preset file | Implementation | Approach |
| --- | --- | --- | --- | --- |
| Reference Baselines | Long Context | `reference_long_context_agent.yaml` | `utils/agent.py` | Answers from the supplied context without an external memory store |
| Reference Baselines | Embedding RAG | `reference_embedding_rag.yaml` | `methods/embedding_rag/embedding_retriever.py` | Retrieves passages by embedding similarity |
| Reference Baselines | BM25 RAG | `reference_simple_rag_bm25.yaml` | `utils/agent.py` | Ranks passages by lexical relevance using BM25 |
| Sequential Context Architectures | MemAgent | `sequential_memagent.yaml` | `methods/memagent/` | Recurrent sequential-memory baseline |
| Sequential Context Architectures | Mem0 | `sequential_mem0.yaml` | `methods/mem0/source/mem0/` | Sequential memory storage with persistent structured state |
| Sequential Context Architectures | MemoChat | `sequential_memochat.yaml` | `methods/memochat/memochat_adapter.py` | Sequential dialogue memory with rolling summaries |
| Structured Topology | Cognee | `topological_cognee.yaml` | `methods/cognee/source/cognee/` | Graph-structured memory runtime |
| Structured Topology | Zep Local | `topological_zep_local.yaml` | `methods/zep_local/main.py` | Builds and queries a local memory graph with Graphiti and Neo4j |
| Structured Topology | MemTree | `topological_memtree.yaml` | `methods/memtree/memtree_adapter.py` | Tree-structured memory organization with provenance |
| Structured Topology | MemoryOS | `hybrid_memoryos.yaml` | `methods/memoryos/memoryos_adapter.py` | Hierarchical memory organized into segments and pages |
| Structured Topology | A-MEM | `hybrid_a_mem.yaml` | `methods/a_mem/a_mem_adapter.py` | Retrieval over a network of linked memory notes |
| Structured Topology | GraphRAG | `topological_graph_rag.yaml` | `methods/graph_rag/graph_rag.py` | Structured graph-based retrieval baseline |
| Structured Topology | HippoRAG | `topological_hippo_rag_v2_openai.yaml` | `methods/hipporag/` | Combines fact retrieval and passage similarity with personalized PageRank |
| Structured Topology | RAPTOR | `topological_raptor.yaml` | `methods/raptor/raptor.py` | Hierarchical cluster-and-summarize retrieval baseline |
| Structured Topology | Zep | `topological_zep.yaml` | `methods/zep/zep.py` | Cloud-backed graph-memory integration |
| Multi-Paradigm Hybrid Architectures | Letta | `hybrid_letta.yaml` | `utils/agent.py` | Manages agent state through the bundled Letta runtime |
| Multi-Paradigm Hybrid Architectures | LightMem | `hybrid_lightmem.yaml` | `methods/lightmem/lightmem_adapter.py` | Layered memory construction and retrieval |
| Multi-Paradigm Hybrid Architectures | SimpleMem | `hybrid_simplemem.yaml` | `methods/simplemem/simplemem_adapter.py` | Hybrid semantic, keyword, and structured retrieval |
| Multi-Paradigm Hybrid Architectures | MemOS | `hybrid_memos.yaml` | `methods/MemOS/source/src/` | Writes and retrieves memories through MemOS memory cubes |
| Multi-Paradigm Hybrid Architectures | EverOS | `hybrid_everos.yaml` | `methods/everos/everos_adapter.py` | Stores conversation chunks in an external service and retrieves memories by query |
| Multi-Paradigm Hybrid Architectures | [ClickHouse Loom](https://github.com/ClickHouse/loom) | `hybrid_clickhouse_loom.yaml` | [`methods/clickhouse_loom/`](methods/clickhouse_loom/README.md) | Stores conversation chunks on a self-hosted ClickHouse server and retrieves them with hybrid search |
| Multi-Paradigm Hybrid Architectures | Self-RAG | `hybrid_self_rag.yaml` | `methods/self_rag/self_rag.py` | Retrieves on demand and checks document relevance and support for candidate answers |
| Multi-Paradigm Hybrid Architectures | MemoRAG | `hybrid_memo_rag.yaml` | `methods/memorag/` | Cache-heavy retrieval pipeline for long contexts |


## 📊 Benchmark Overview

For conversational memory, use LoCoMo to test whether an agent can combine evidence across turns and LongMemEval-S to check whether it recalls the latest answer after a fact changes. To study how an agent applies prior experience to later actions, use the sequence of interactive database tasks in DB-Bench.

| Workload | Task | What it measures | Task configurations |
| --- | --- | --- | --- |
| LoCoMo | Long-dialogue QA | Finding and combining evidence for single-hop, multi-hop, temporal and open-domain questions | [LoCoMo QA](benchmark/locomo/config/Locomo_qa.yaml) |
| LongMemEval | Cross-session memory | Recalling facts, reasoning about time and tracking updates across sessions | [LongMemEval-S](benchmark/memoryagentbench/Accurate_Retrieval/config/LongMemEval/Longmemeval_s.yaml) |
| MemoryAgentBench | Retrieval, conflict resolution and learning | Event retrieval, resolution of conflicting facts and in-context learning for intent classification | [EventQA](benchmark/memoryagentbench/Accurate_Retrieval/config/EventQA/Eventqa_full.yaml) · [FactConsolidation](benchmark/memoryagentbench/Conflict_Resolution/config/Factconsolidation_mh_6k.yaml) · [Banking77](benchmark/memoryagentbench/Test_Time_Learning/config/ICL/ICL_banking77.yaml) |
| LongBench-v2 | Long-context reasoning | Multiple-choice accuracy across context lengths and difficulty levels | [LongBench-v2](benchmark/longbench/config/LongBench_v2.yaml) |
| DB-Bench | Interactive database tasks | Correctness of query results and changes to MySQL state after multiple SQL interactions | [DB-Bench](benchmark/lifelongagentbench/db_bench/config/DBBench.yaml) |

LongMemEval-S and EventQA share the same MemoryAgentBench download. The task YAML selects which records to load. See the [benchmark guide](benchmark/README.md#table-of-contents) for data sources and versions, or the [microbenchmark protocols](benchmark/README.md#microbenchmarks) to study individual memory modules.

## ⚙ Configuration Conventions

The method preset controls model selection, service endpoints and retrieval settings. The dataset configuration determines the inputs and scope of the task. When editing a preset in `config/`, check which of the following fields it uses.

| Method field | Purpose |
| --- | --- |
| `provider` | Chat-model backend type, typically `openai_compatible` in the default presets |
| `model` | Name or identifier of the chat model on the server |
| `base_url` | Endpoint for the chat model server |
| `embedding_provider` | Backend type for embedding generation when the method uses vector retrieval |
| `embedding_model` | Embedding model name or path, depending on the backend |
| `embedding_base_url` | Endpoint for the embedding model server |
| `*_api_key_env` | Environment variable name used to resolve API keys at runtime |
| `retrieve_num` | Retrieval depth or top-`k` used by retrieval-enabled methods |

Some presets have dedicated endpoints. LightMem uses `lightmem_base_url`, while A-MEM uses `a_mem_base_url` for chat and `a_mem_embedding_base_url` for embeddings. Zep Local can use `zep_local_answer_base_url` to select a separate service for answer generation.


## 📦 Output Artifacts

For batch question answering, the results JSON contains individual responses and scores alongside aggregate metrics. DB-Bench records tasks in order and checks the run manifest and existing records before resuming. The table lists the default locations for both types of evaluation.

| Artifact type | Default location | Description |
| --- | --- | --- |
| Result JSON | `results/outputs/<model>/<dataset>/<name_tag>_results.json` | Main evaluation output with metrics, query-level records, and summary fields |
| Agent states | `results/agents/` | Persisted agent memory, retrieval caches, and method-specific state |
| DB-Bench run | `results/lifelongagentbench/db_bench/<agent>/` | Ordered predictions, run manifest, summary, logs, and method state |
| Run logs | Console | DB-Bench also writes `run.log` in its run directory. Other log files depend on the method and its configuration. |

**Default directory layout**

```text
results/
├── outputs/                                     # evaluation outputs grouped by model and dataset
│   └── <model>/                                 # model or method preset
│       └── <dataset>/                           # evaluation task
│           └── <name_tag>_results.json          # primary result file with metrics and records
├── agents/                                      # persisted agent state and retrieval caches
│   └── <model_or_method>/                       # model or method
└── lifelongagentbench/db_bench/<agent>/         # DB-Bench manifest, JSONL records, summary, and state
    └── run.log                                  # DB-Bench execution log
```

**Custom output directory**

Set `--artifact_root` to a different directory for each run to keep its results and saved state separate. This example writes EventQA results under `/path/to/artifacts/outputs/` and preserves the subdirectories for the model and task.

```bash
python main.py \
  --agent_config config/reference_long_context_agent.yaml \
  --dataset_config benchmark/memoryagentbench/Accurate_Retrieval/config/EventQA/Eventqa_full.yaml \
  --artifact_root /path/to/artifacts
```

## 🤔 FAQ

<details>
<summary><b>Are the datasets bundled with the repository?</b></summary>
<br/>
The separate <code>MemoryData-Evaluation.zip</code> archive contains the inputs for all five workloads and four module-level microbenchmarks. Follow <a href="#step-3-prepare-datasets">Step 3</a> to extract and configure the data.
</details>

<details>
<summary><b>Do I need to reinstall dependencies when switching methods or datasets?</b></summary>
<br/>
You can usually reuse the installed dependencies when both runs use the same Conda environment. Before switching methods, check that the new preset has access to its model services and any external storage it requires. For MemOS or MemoRAG, activate <code>memorydata-memos</code> or <code>memorydata-memorag</code> respectively.
</details>

<details>
<summary><b>Which model providers are supported?</b></summary>
<br/>
Most presets support OpenAI-compatible chat and embedding services. Support for other providers varies by method. See <a href="#-configuration-conventions">Configuration Conventions</a> for endpoint fields and API key environment variables.
</details>

<details>
<summary><b>How do I start a fresh run or retry failed tasks?</b></summary>
<br/>
For batch evaluations, <code>--force</code> deletes saved results, rebuilds local agent state and resets supported external stores. To retry failed queries when resuming, use <code>--retry_failed_queries</code>.<br/><br/>DB-Bench resumes tasks in order and rejects both flags. Rerun the original command to retry a failed final task, or select a new <code>--artifact_root</code> to start over.
</details>


## 📒 Citation

If you find this benchmark suite useful in your research, please cite:

```bibtex
@article{zhoumemorydata2026,
    title={Are We Ready For An Agent-Native Memory System?},
    author={Wei Zhou and Xuanhe Zhou and Shaokun Han and Hongming Xu and Guoliang Li and Zhiyu Li and Feiyu Xiong and Fan Wu},
    year={2026},
    journal={arXiv preprint arXiv:2606.24775},
    url={https://arxiv.org/abs/2606.24775}
}
```
