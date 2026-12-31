# Datasets and workloads

This guide covers the datasets, versions and evaluation protocols for MemoryData. For a first run, choose a [method and workload](../README.md#step-4-run-experiments) and check the [default paths](#default-paths). To reproduce a reported result, find its inputs in the [experiment index](#experiment-index).

## Table of Contents

- [1. Dataset setup](#dataset-setup)
  - [1.1 Evaluation package](#evaluation-package)
  - [1.2 Default paths](#default-paths)
- [2. Evaluation datasets](#evaluation-datasets)
  - [2.1 LoCoMo (RQ1–RQ5)](#locomo)
  - [2.2 LongMemEval (RQ1, RQ3–RQ5)](#longmemeval)
  - [2.3 MemoryAgentBench (RQ1, RQ3–RQ5)](#memoryagentbench)
  - [2.4 LongBench-v2 (RQ4, RQ5)](#longbench-v2)
  - [2.5 DB-Bench (RQ1)](#db-bench)
- [3. Microbenchmarks](#microbenchmarks)
  - [3.1 History growth (M1, M2)](#history-growth)
  - [3.2 Retrieval scaling (M3)](#retrieval-scaling)
  - [3.3 Revision tracking (M4)](#revision-tracking)
- [4. Experiment index](#experiment-index)
  - [4.1 Research questions (RQ1–RQ5)](#research-questions)
  - [4.2 Memory modules (M1–M4)](#module-experiments)

<a name="dataset-setup"></a>

## 1. Dataset setup

Run the commands below from the repository root. All paths are relative to this directory unless otherwise noted.

<a name="evaluation-package"></a>

### 1.1 Evaluation package

Download **`MemoryData-Evaluation.zip`** from [Zenodo (DOI 10.5281/zenodo.25313024)](https://doi.org/10.5281/zenodo.25313024) for all five workloads and four module-level microbenchmarks. Extract the archive at the repository root and verify the checksums before running an evaluation.

```bash
archive=/path/to/MemoryData-Evaluation.zip
unzip -n "$archive"
unzip -p "$archive" datasets/SHA256SUMS | (cd datasets && sha256sum -c -)
```

> **When switching versions**, extract into a clean directory. The `-n` option preserves existing files, so an older copy can cause checksum verification to fail.

**Optional preparation tools.** The same Zenodo record provides `MemoryData-Preparation.zip`, which contains `locomo.py`, `longbench.py` and `workloads.py`. To rebuild the two fixed samples or the three microbenchmark files, extract it in a separate working directory and follow its README.

**Licenses.** Each dataset retains its upstream terms. The evaluation archive includes the available license texts in `datasets/licenses/`. LoCoMo and its derived workloads use [CC BY-NC 4.0](https://github.com/snap-research/locomo/blob/a9f0a462c37e3c2e5285aec393e0598e03fc9e4d/LICENSE.txt), LongBench-v2 uses Apache 2.0, and LongMemEval and MemoryAgentBench use MIT. The pinned LifelongAgentBench dataset revision does not specify a license for DB-Bench.

<a name="default-paths"></a>

### 1.2 Default paths

All five workloads use the [packaged inputs](#evaluation-datasets) by default. After extraction, keep the following directory structure under the repository root.

```text
datasets/
├── LoCoMo/
│   └── locomo_600.json
├── LongMemEval/
│   └── longmemeval_s_cleaned.json
├── MemoryAgentBench/
│   └── eval_dataset_collection/
│       ├── Accurate_Retrieval/
│       │   ├── data-00000-of-00001.arrow
│       │   ├── dataset_info.json
│       │   └── state.json
│       ├── Conflict_Resolution/
│       │   ├── data-00000-of-00001.arrow
│       │   ├── dataset_info.json
│       │   └── state.json
│       ├── Long_Range_Understanding/
│       │   ├── data-00000-of-00001.arrow
│       │   ├── dataset_info.json
│       │   └── state.json
│       ├── Test_Time_Learning/
│       │   ├── data-00000-of-00001.arrow
│       │   ├── dataset_info.json
│       │   └── state.json
│       └── dataset_dict.json
├── longBench/
│   └── longbench_v2_150/
│       ├── train/
│       │   ├── data-00000-of-00001.arrow
│       │   ├── dataset_info.json
│       │   └── state.json
│       └── dataset_dict.json
├── LifelongAgentBench/
│   └── datasets/
│       └── db_bench/
│           ├── train/
│           │   ├── data-00000-of-00001.arrow
│           │   ├── dataset_info.json
│           │   └── state.json
│           └── dataset_dict.json
├── microbenchmarks/
│   ├── history_growth.jsonl
│   ├── retrieval_scaling.jsonl
│   └── revision_tracking.jsonl
├── licenses/
│   ├── LoCoMo.txt
│   ├── LongBench-v2.txt
│   ├── LongMemEval.txt
│   └── MemoryAgentBench.txt
├── README.md
└── SHA256SUMS
```

If a packaged LoCoMo or LongBench-v2 file is missing, the loader prompts you to extract the archive. MemoryAgentBench and DB-Bench can fetch missing data from upstream, where the latest version may differ from the packaged one.

<a name="evaluation-datasets"></a>

## 2. Evaluation datasets

Select a workload for its configuration and upstream version, or use the [research question index](#research-questions) to find inputs by experiment. The LongMemEval and MemoryAgentBench rows share the same experiment IDs because those experiments use the LongMemEval-S task in MemoryAgentBench.

| Workload | Description | Default input | Experiment IDs |
| --- | --- | --- | --- |
| [LoCoMo](#locomo) | Long-dialogue QA across 10 conversations and 600 questions | `datasets/LoCoMo/locomo_600.json` | RQ1–RQ5 |
| [LongMemEval](#longmemeval) | Cross-session recall and knowledge updates across 300 questions | `datasets/MemoryAgentBench/eval_dataset_collection/` (inference)<br/>`datasets/LongMemEval/longmemeval_s_cleaned.json` (annotations) | RQ1, RQ3–RQ5 |
| [MemoryAgentBench](#memoryagentbench) | Memory tasks covering accurate retrieval, test-time learning and conflict resolution | `datasets/MemoryAgentBench/eval_dataset_collection/` | RQ1, RQ3–RQ5 |
| [LongBench-v2](#longbench-v2) | Long-context reasoning on 150 multiple-choice questions | `datasets/longBench/longbench_v2_150/` | RQ4, RQ5 |
| [DB-Bench](#db-bench) | A sequence of 500 interactive MySQL tasks | `datasets/LifelongAgentBench/datasets/db_bench/` | RQ1 |

<a name="locomo"></a>

### 2.1 LoCoMo (RQ1–RQ5)

The 600 questions cover all 10 conversations in [LoCoMo-10](https://github.com/snap-research/locomo/blob/cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc/data/locomo10.json). The selection script (`locomo.py`) allocates questions proportionally by category, conversation and evidence attributes (image captions, number of evidence entries and position). It takes questions in source order within each group. [Locomo_qa.yaml](locomo/config/Locomo_qa.yaml) runs all four packaged categories by default.

```yaml
test_files: datasets/LoCoMo/locomo_600.json
locomo_categories: null
```

| Category | Filter | Questions out of 600 | Previous run tag |
| --- | --- | ---: | --- |
| Multi-hop | `[1]` | 110 | `cat1_multi_hop` |
| Temporal | `[2]` | 125 | `cat2_temporal` |
| Open-domain | `[3]` | 37 | `cat3_open_domain` |
| Single-hop | `[4]` | 328 | `cat4_single_hop` |

To evaluate one category, set `locomo_categories` to its filter and leave `tag: null` for a new run. To resume a run from a previous category preset, reuse its original input file, filter and tag.

**Full dataset.** To run the original questions, set `test_files: datasets/LoCoMo/locomo10.json` and leave `locomo_categories: null`.

**Scoring.** For Fig. 6(e–f), compute token-level Answer F1 and Answer Recall for each category, then average the four category scores with equal weight. Answer Recall measures the fraction of reference answer tokens covered by the prediction. For evidence retrieval, `locomo_recall@5` measures the fraction of annotated evidence covered by the top five results.

<a name="longmemeval"></a>

### 2.2 LongMemEval (RQ1, RQ3–RQ5)

**Inference.** [Longmemeval_s.yaml](memoryagentbench/Accurate_Retrieval/config/LongMemEval/Longmemeval_s.yaml) selects five contexts from the `Accurate_Retrieval` split of [MemoryAgentBench](#memoryagentbench) by matching `metadata.source` to the literal value `longmemeval_s*`. For each context, the agent builds memory incrementally and answers 60 questions in order, for a total of 300 questions.

<a name="longmemeval-annotations"></a>

**Annotations.** [`longmemeval_s_cleaned.json`](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/blob/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json) contains 500 source questions with their session histories. Match the 300 IDs in `metadata.question_ids` to `question_id` in this file, preserving the order within each context. For the RQ3 and RQ4 analyses, filter the matched records by `question_type`. RQ3 uses `knowledge-update` (45 questions) and `temporal-reasoning` (75), and RQ4 uses `multi-session` (75).

**Scoring.** Figure 6(a–d) reports Substring EM, ROUGE-L F1, ROUGE-L Recall and LLM Judge Accuracy. For panel (d), score each run separately with GPT-5.5. The judge reads `OPENAI_API_KEY` and `OPENAI_BASE_URL` by default. Use `--base-url` to override the endpoint and `--num-runs` to set the number of judgments per answer.

```bash
python -m evaluation.longmemeval.evaluate_longmemeval_judge \
  --judge-model gpt-5.5 \
  --dataset-json datasets/LongMemEval/longmemeval_s_cleaned.json \
  /path/to/run_results.json
```

**Optional download.** To obtain the annotations separately, run the following command in a clean working directory.

```bash
mkdir -p datasets/LongMemEval
curl -fL https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json \
  -o datasets/LongMemEval/longmemeval_s_cleaned.json
```

<a name="memoryagentbench"></a>

### 2.3 MemoryAgentBench (RQ1, RQ3–RQ5)

The archive contains all four [MemoryAgentBench splits](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/tree/00d1946269e29b41eed74511997afa8171b91e08/data) in Hugging Face `save_to_disk` format. The reported experiments use the 300 [LongMemEval-S questions](#longmemeval) in `Accurate_Retrieval`. Other available tasks include [EventQA](memoryagentbench/Accurate_Retrieval/config/EventQA/Eventqa_full.yaml) for retrieval, [FactConsolidation](memoryagentbench/Conflict_Resolution/config/Factconsolidation_mh_6k.yaml) for conflict resolution and [Banking77](memoryagentbench/Test_Time_Learning/config/ICL/ICL_banking77.yaml) for in-context learning.

**Optional download.** To obtain the same collection without the evaluation archive, run the following command in a clean working directory.

```bash
python - <<'PY'
from datasets import load_dataset
data = load_dataset("ai-hyz/MemoryAgentBench", revision="00d1946269e29b41eed74511997afa8171b91e08")
data.save_to_disk("datasets/MemoryAgentBench/eval_dataset_collection")
PY
```

<a name="longbench-v2"></a>

### 2.4 LongBench-v2 (RQ4, RQ5)

The selection script (`longbench.py`) groups the 503 questions in the [LongBench-v2 train split](https://huggingface.co/datasets/THUDM/LongBench-v2/blob/2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9/data.json) by domain, context length and difficulty, then draws 150 proportionally across groups using seed 42. The sample contains 54 short, 63 medium and 33 long questions, sorted by `_id`. [LongBench_v2.yaml](longbench/config/LongBench_v2.yaml) loads the sample directly from the extracted Hugging Face directory.

**Full dataset.** To run all 503 questions, set `test_files: datasets/longBench/datasets`. The existing `max_test_samples` limit covers the full split.

<a name="db-bench"></a>

### 2.5 DB-Bench (RQ1)

The archive includes all 500 tasks in the [LifelongAgentBench `db_bench` train split](https://huggingface.co/datasets/csyq/LifelongAgentBench/tree/75054b60177d4dcddb93b984413ff799b0a1fdbc/db_bench). [DBBench.yaml](lifelongagentbench/db_bench/config/DBBench.yaml) reads them in their original order (indices 0–499), so the agent can draw on previous tasks. If you use the official JSON mapping, set `paths.data_file` to its path.

**Scoring.** Fig. 6(g–h) reports SQL Exact Match and Task Success Rate. The [DB-Bench guide](lifelongagentbench/db_bench/README.md) explains how to set up Docker, select prior sessions and verify results against the official task environment.

**Optional download.** To obtain the tasks directly from LifelongAgentBench, run the following command in a clean working directory.

```bash
python - <<'PY'
from datasets import load_dataset
data = load_dataset("csyq/LifelongAgentBench", data_dir="db_bench",
                    revision="75054b60177d4dcddb93b984413ff799b0a1fdbc")
data.save_to_disk("datasets/LifelongAgentBench/datasets/db_bench")
PY
```

<a name="microbenchmarks"></a>

## 3. Microbenchmarks

The four microbenchmarks use three self-contained UTF-8 JSONL files in `datasets/microbenchmarks/`. M1 (representation and storage) and M2 (extraction) share the same conversations, questions and checkpoints. M3 (retrieval and routing) varies the index size, and M4 (maintenance) varies the number of sessions since the last knowledge update.

| Workload | File | Rows | Unique questions |
| --- | --- | ---: | ---: |
| [History growth](#history-growth) (M1, M2) | `history_growth.jsonl` | 10 conversations | 75 |
| [Retrieval scaling](#retrieval-scaling) (M3) | `retrieval_scaling.jsonl` | 50 ordered corpora | 263 |
| [Revision tracking](#revision-tracking) (M4) | `revision_tracking.jsonl` | 33 revision histories | 33 |

Each row contains the inputs, questions, reference answers and scoring annotations for one conversation, corpus or revision history. The [microbenchmark reader](microbenchmarks/loader.py) streams rows without requiring a model service or GPU. Pass the filename without `.jsonl` to `load_workload` and optionally set `data_dir` to read from another directory.

```python
from benchmark.microbenchmarks.loader import load_workload

for row in load_workload("retrieval_scaling"):
    print(row["target_sample_id"], row["record_budget"], len(row["questions"]))
    # Index each record's text under its record_id, in the supplied order.
```

Use the questions at each checkpoint or index size as described below. Keep reference answers and scoring annotations out of the model prompt.

<a name="history-growth"></a>

### 3.1 History growth (M1, M2)

M1 measures how well stored representations preserve early evidence as the conversation grows and how much storage they require. M2 uses the same inputs to measure extraction quality and write cost. The 75 questions span 10 LoCoMo conversations, with all supporting turns in the first 128 turns of each conversation.

Process each conversation once in chronological order. At each `turn_count` in `checkpoints` (128, 192, 256, 320 and the full conversation), ask the same questions before ingesting more turns. For each question, match the IDs in `evidence_record_ids` to the `record_id` of each supporting turn. Use these links to locate memory entries derived from those turns. The `token_count_qwen3_8b` field records the cumulative input length at each checkpoint.

<a name="retrieval-scaling"></a>

### 3.2 Retrieval scaling (M3)

M3 measures how index size affects retrieval accuracy and latency while the questions and supporting evidence stay fixed. Each of the 10 LoCoMo target conversations appears in five corpora containing 700, 1,400, 2,800, 4,200 and 5,882 records. Larger corpora add distractors before the complete target conversation.

Build a fresh index for each row by inserting `records` in the supplied order, using `record_id` as the identifier and `text` as the content. The text already includes the speaker. Run the row’s `questions` against this index and compare the top five retrieved IDs with `evidence_record_ids`. At each index size, report Recall@5 and the 95th percentile of retrieval latency across the same 263 questions.

<a name="revision-tracking"></a>

### 3.3 Revision tracking (M4)

M4 tests whether an agent retains updated facts as new sessions arrive. Of the 45 [LongMemEval-S knowledge-update questions](#longmemeval-annotations) in MemoryAgentBench, 33 have at least four sessions after the final session containing the answer. The packaged file includes these 33 histories. Rebuilding it requires the original LongMemEval-S annotations.

Process `haystack_sessions` in chronological order with their dates and session IDs. At each checkpoint, ingest the session at `end_session_index` before asking the question, then continue with the next session. The first checkpoint follows the final revision immediately. Repeat the same question after each of the next four sessions to track whether the answer stays current.

**Optional retry check.** Can a correct answer hide a duplicate write? Run this offline [synthetic example](microbenchmarks/revision_retry.py) from the repository root with Python 3.10+ and the standard library.

```bash
python -m benchmark.microbenchmarks.revision_retry
```

The [fixture](microbenchmarks/fixtures/revision_tracking.jsonl) moves a meeting from Friday to Monday in session 6. The script prints one JSON record per case and checks the five M4 reads, write attempts and stored session IDs.

| Case | Attempts | Rows stored | Copies of session 6 | Monday reads |
| --- | ---: | ---: | ---: | ---: |
| No failure | 10 | 10 | 1 | 5/5 |
| Timeout before writing session 6, then retry | 11 | 10 | 1 | 5/5 |
| Lost acknowledgement after writing, then append again | 11 | 11 | 2 | 5/5 |
| Same lost acknowledgement, deduplicate by session ID | 11 | 10 | 1 | 5/5 |

Sessions 3 and 8 have identical text and must both survive. A session ID works here because each session has one write. For multiple writes per session, use a stable ID per operation. The example uses the workload loader and simulates storage, retry and recall. It runs separately from the 33 histories and does not change benchmark scores.

<a name="experiment-index"></a>

## 4. Experiment index

Follow the file links to find the dataset configuration or microbenchmark protocol for each figure and table.

<a name="research-questions"></a>

### 4.1 Research questions (RQ1–RQ5)

For LongMemEval-S, `eval_dataset_collection/` provides the [inference inputs](#longmemeval) and `longmemeval_s_cleaned.json` provides the [session histories and annotations](#longmemeval-annotations).

| ID | Evaluation | Files or directories | Reference |
| --- | --- | --- | --- |
| RQ1 | Overall effectiveness | [`locomo_600.json`](#locomo), [`eval_dataset_collection/`](#memoryagentbench), [`db_bench/`](#db-bench), and [`longmemeval_s_cleaned.json`](#longmemeval-annotations) (judge only) | Fig. 6 |
| RQ2 | Retrieval fidelity with annotated evidence | [`locomo_600.json`](#locomo) | Fig. 7 |
| RQ3 | Update robustness | [`locomo_600.json`](#locomo) (temporal), [`eval_dataset_collection/`](#memoryagentbench) with [`longmemeval_s_cleaned.json`](#longmemeval-annotations) (knowledge updates and temporal reasoning) | Table 2 |
| RQ3 | Backbone comparison | [`locomo_600.json`](#locomo) | Fig. 8 |
| RQ4 | Context length, session history and evidence distance | (a) [`longbench_v2_150/`](#longbench-v2), (b) [`eval_dataset_collection/`](#memoryagentbench) with [`longmemeval_s_cleaned.json`](#longmemeval-annotations), (c) [`locomo_600.json`](#locomo) | Fig. 9 |
| RQ5 | Cost–effectiveness frontier | [`locomo_600.json`](#locomo) and [`eval_dataset_collection/`](#memoryagentbench) | Fig. 10(a) |
| RQ5 | Operation latency across workloads | [`locomo_600.json`](#locomo), [`eval_dataset_collection/`](#memoryagentbench), and [`longbench_v2_150/`](#longbench-v2) | Fig. 10(b) |

<a name="rq1-settings"></a>

**Figure 6.** The default backbone was Qwen3-8B, with Long Context and Embedding RAG as baselines. Each bar shows the mean of three independent runs and the error bars show one sample standard deviation. The LongMemEval and LoCoMo results labeled Zep used [Zep Local](../config/topological_zep_local.yaml).

<a name="module-experiments"></a>

### 4.2 Memory modules (M1–M4)

Each row pairs the controlled input used in Figure 11 with the evaluation datasets used to compare variants of the same module.

| Module | Microbenchmark input | Evaluation datasets | References |
| --- | --- | --- | --- |
| **M1** Representation and storage | [`history_growth.jsonl`](#history-growth) | [LoCoMo](#locomo) and [LongMemEval-S](#longmemeval) | Fig. 11(a), Table 5 |
| **M2** Extraction | [`history_growth.jsonl`](#history-growth) | [LoCoMo](#locomo) and [LongMemEval-S](#longmemeval) | Fig. 11(b), Table 3 |
| **M3** Retrieval and routing | [`retrieval_scaling.jsonl`](#retrieval-scaling) | [LoCoMo](#locomo) and [LongMemEval-S](#longmemeval) | Fig. 11(c), Table 4 |
| **M4** Maintenance | [`revision_tracking.jsonl`](#revision-tracking) | [LoCoMo](#locomo) | Fig. 11(d), Fig. 12 |
