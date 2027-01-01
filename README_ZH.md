<div align="center">
  <h1><img src="./Memory.png" alt="MemoryData logo" width="96" align="middle" />&nbsp;MemoryData</h1>
  <p><b>面向记忆增强 Agent 的统一基准测试套件</b></p>
  <p><i>“一套基准套件。五项工作负载。二十二种方法预设。一致的执行接口。”</i></p>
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
  <a href="./README.md">English</a> &nbsp;|&nbsp; <b>简体中文</b>
</div>

<br/>

<div align="center">
  <a href="#-简介">简介</a> &nbsp;•&nbsp;
  <a href="#-特性">特性</a> &nbsp;•&nbsp;
  <a href="#-快速开始">快速开始</a> &nbsp;•&nbsp;
  <a href="#-仓库结构">仓库结构</a> &nbsp;•&nbsp;
  <a href="#-方法概览">方法</a> &nbsp;•&nbsp;
  <a href="#-基准测试概览">基准</a> &nbsp;•&nbsp;
  <a href="#-配置约定">配置</a> &nbsp;•&nbsp;
  <a href="#-输出产物">产物</a> &nbsp;•&nbsp;
  <a href="#-常见问题">常见问题</a> &nbsp;•&nbsp;
  <a href="#-引用">引用</a>
</div>

<br/>

<div align="left">
  <img src="./MemoryData_overview.png" alt="MemoryData main results" width="920" />
  <br/>
  <sub>图 6（RQ1）比较了 12 个记忆系统和 2 个参考基线在 <b>LongMemEval</b>、<b>LoCoMo</b> 和 <b>DB-Bench</b> 上的表现。柱高表示三次独立运行的均值，误差线表示均值上下各一个样本标准差。</sub>
</div>

<br/>

> 📣 **参与进来**
> - 📝 **延伸阅读** —— [Awesome Agent Memory](https://github.com/OpenDataBox/awesome-agent-memory) 收录了与 Agent 记忆相关的研究论文。
> - 🚧 **项目更新** —— 我们将持续补充记忆方法和评测数据集。
> - ⭐ **参与贡献** —— 欢迎通过 [Issue](../../issues) 反馈问题或提出建议，也可以提交 [Pull Request](../../pulls) 贡献代码和文档。



## ✨ 简介

**MemoryData 是面向大语言模型智能体的开源记忆系统评测套件。** 它帮助研究者和开发者比较不同记忆架构在长对话问答、跨会话推理和多轮数据库操作等任务上的表现，并分析任务效果与记忆读写开销之间的权衡。

在**端到端评测**中，MemoryData 通过统一的运行接口支持[五项工作负载](#-基准测试概览)和 [23 种方法预设](#-方法概览)。例如，由于记忆方法与评测任务分别配置，研究者可以在 LoCoMo 上切换 Long Context、Embedding RAG 和 GraphRAG 等方法，使用相同的对话、问题和评分规则比较它们的表现。

在**模块级分析**中，MemoryData 从数据管理的角度设计了[四项微基准](benchmark/README.md#microbenchmarks)，分别对应记忆系统的四个模块。在相同的对话历史增长过程中，（1）表示与存储评测考查早期证据的保留效果与存储开销，（2）信息提取评测考查提取质量与写入开销，（3）检索与路由评测分析索引规模对检索准确率和延迟的影响，（4）记忆维护评测则检验智能体在知识更新后能否立即给出最新答案，并在后续会话中保持回答准确。


## 📚 特性

<table>
<tr>

<td width="50%">

**🚀 统一评测入口**<br/>
批量问答和 DB-Bench 的多轮 SQL 交互均通过 `main.py` 启动，由 `--dataset_config` 指定任务及评测流程。

</td>
<td width="50%">

**🧩 23 种方法预设**<br/>
每份 YAML 预设定义模型、服务端点和方法参数。通过 `--agent_config` 切换方法时，可以保留原有的任务配置。

</td>
</tr>
<tr>
<td>

**📊 5 项评测工作负载**<br/>
套件支持 LoCoMo、LongMemEval、MemoryAgentBench、LongBench-v2 和 DB-Bench，覆盖对话记忆、长上下文推理与数据库操作。

</td>
<td>

**🗂 按架构查找方法**<br/>
[方法概览](#-方法概览)按参考基线、序列上下文、结构拓扑和多范式混合四类列出各方法的预设文件与实现入口。

</td>
</tr>
<tr>
<td>

**📦 结构化评测结果**<br/>
评测结果默认保存在 `results/` 下，也可通过 `--artifact_root` 为每次实验单独保存结果、Agent 状态和检索缓存。

</td>
<td>

**🖥 可复现的 Linux 环境**<br/>
20 种预设共用默认的 Python 3.11 环境，MemOS 和 MemoRAG 各有独立的 Conda 环境，以隔离依赖版本冲突。

</td>
</tr>
</table>


## 🕹 快速开始

首次运行建议使用默认的 Long Context 预设，在 MemoryAgentBench 的 EventQA 任务上评测一道题，依次验证数据加载、模型调用和结果保存。此示例需要 Linux、Conda 和兼容 OpenAI API 的对话模型服务。若要运行 DB-Bench，还需在本机启动 Docker 服务以运行 MySQL。

### 第一步：创建环境

请在仓库根目录下创建并激活所选方法对应的环境。首次运行 EventQA 示例时，只需按下方的默认环境说明安装并验证 `memorydata`。三套环境均使用 Python 3.11，MemOS 和 MemoRAG 各自使用独立环境，以满足不同的依赖版本要求。

| Conda 环境 | 适用方法 | 环境配置文件 |
| --- | --- | --- |
| `memorydata` | 除 MemOS 和 MemoRAG 外的所有公开预设 | [`environment.yml`](environment.yml) |
| `memorydata-memos` | MemOS | [`environment-memos.yml`](environment-memos.yml) |
| `memorydata-memorag` | MemoRAG | [`environment-memorag.yml`](environment-memorag.yml) |

默认环境和 MemoRAG 环境均从 `requirements.txt` 安装公共依赖。MemoRAG 还需要 NVIDIA GPU 和兼容的驱动程序，并需在激活环境后安装 MInference。

**默认环境**

```bash
conda env create -f environment.yml
conda activate memorydata
python -m pip check
# 预期输出：No broken requirements found.
python -c "import torch, faiss; print(torch.__version__, faiss.__version__)"
# 预期输出：2.13.0+cu129 1.12.0
```

**MemOS 环境**

```bash
conda env create -f environment-memos.yml
conda activate memorydata-memos
python -m pip check
# 预期输出：No broken requirements found.
python -c "import torch, openai, transformers; print(torch.__version__, openai.__version__, transformers.__version__)"
# 预期输出：2.13.0+cu129 1.109.1 4.57.6
```

**MemoRAG 环境**

```bash
conda env create -f environment-memorag.yml
conda activate memorydata-memorag
CUDA_HOME="$CONDA_PREFIX" uv pip install --no-build-isolation-package minference minference==0.1.6.0
python -m pip check
# 预期输出：No broken requirements found.
python -c "import torch, faiss, minference; print(torch.__version__, torch.cuda.is_available(), faiss.__version__, minference.__version__)"
# 在受支持的 GPU 主机上预期输出：2.13.0+cu129 True 1.9.0 0.1.6.0
```

### 第二步：配置模型端点与密钥

运行 EventQA 示例前，请打开 `config/reference_long_context_agent.yaml`，将 `model` 和 `base_url` 设为对话服务提供的模型名称和 API 地址。使用兼容 OpenAI API 的服务时，保留 `provider: openai_compatible`。模型可以通过 vLLM 等工具部署在本地，也可以使用托管服务。

切换方法时，请检查所选预设是否需要额外的模型或服务。例如，若智能体与 SimpleMem 共用对话服务，请将 `base_url` 和 `simplemem_base_url` 设为同一地址，并通过 `embedding_model` 和 `embedding_base_url` 指定嵌入模型及其端点。其他方法的专用字段见[配置约定](#-配置约定)。

将密钥保存在预设指定的环境变量中，YAML 文件中的 `*_api_key_env` 字段填写变量名。

| 变量 | 使用方 | 说明 |
| --- | --- | --- |
| `OPENAI_API_KEY` | 大多数预设 | 用于对话与嵌入调用的默认密钥变量 |
| `OPENAI_API_BASE` | MemOS 示例环境 | 使用 MemOS 专属配置时请参考 `methods/MemOS/config/.env.example` |

### 第三步：准备数据集

**使用默认数据：** 运行 EventQA 示例时，MemoryData 会先查找本地的 MemoryAgentBench 数据，缺失时从上游获取。离线运行前，请按各工作负载的[默认路径](benchmark/README.md#default-paths)准备数据。

**复现指定实验：**　从 [Zenodo](https://doi.org/10.5281/zenodo.25313024) 下载 [`MemoryData-Evaluation.zip`](benchmark/README.md#evaluation-package) 并解压到仓库根目录，即可获得五项工作负载和四项模块微基准的评测数据。各任务的默认配置会直接读取下表所列路径中的数据。[基准指南](benchmark/README.md#evaluation-datasets)列出了各数据集的上游版本，并说明了如何切换到完整的 LoCoMo 和 LongBench-v2 数据集。

| 工作负载 | 评测输入 | 本地路径 | 实验编号 |
| --- | --- | --- | --- |
| [LoCoMo](benchmark/README.md#locomo) | 10 段对话，四类问题共 600 题 | `datasets/LoCoMo/locomo_600.json` | RQ1–RQ5 |
| [LongMemEval](benchmark/README.md#longmemeval) | LongMemEval-S 跨会话问答任务，共 5 组对话上下文，每组 60 题，合计 300 题 | `datasets/MemoryAgentBench/eval_dataset_collection/`（推理）<br/>`datasets/LongMemEval/longmemeval_s_cleaned.json`（标注） | RQ1、RQ3–RQ5 |
| [MemoryAgentBench](benchmark/README.md#memoryagentbench) | 信息检索、测试时学习与冲突消解任务 | `datasets/MemoryAgentBench/eval_dataset_collection/` | RQ1、RQ3–RQ5 |
| [LongBench-v2](benchmark/README.md#longbench-v2) | 按领域、长度和难度分层抽取的 150 道选择题 | `datasets/longBench/longbench_v2_150/` | RQ4、RQ5 |
| [DB-Bench](benchmark/README.md#db-bench) | 按原始顺序排列的 500 个数据库任务 | `datasets/LifelongAgentBench/datasets/db_bench/` | RQ1 |

**LongMemEval-S 标注：**　RQ1 和 RQ3–RQ5 使用的 300 道 LongMemEval-S 问题来自 MemoryAgentBench 的 `Accurate_Retrieval` 分区。复现 RQ1 的模型裁判评分、RQ3 和 RQ4 的分组分析或重新构建 M4 数据时，请通过问题 ID 关联[原始标注文件](benchmark/README.md#longmemeval-annotations)中对应的记录。该文件收录了 500 道问题及其会话历史。

**模块微基准：**　评测包在 `datasets/microbenchmarks/` 下提供三份独立的 JSONL 文件，分别用于历史增长（M1、M2）、检索规模（M3）和知识更新（M4）实验。各项实验与数据文件、论文图表的对应关系见[实验索引](benchmark/README.md#experiment-index)。

### 第四步：运行实验

运行评测时，通过 `--agent_config` 选择记忆方法，通过 `--dataset_config` 指定评测任务。要运行下表中的任一示例，请将同一行的两条配置路径填入下方命令。运行 DB-Bench 前，请先按 [DB-Bench 指南](benchmark/lifelongagentbench/db_bench/README.md)检查 Docker 环境。

| 工作负载 | 方法配置（`--agent_config`） | 数据集配置（`--dataset_config`） |
| --- | --- | --- |
| LoCoMo | SimpleMem<br/>[`config/hybrid_simplemem.yaml`](config/hybrid_simplemem.yaml) | LoCoMo QA<br/>[`benchmark/locomo/config/Locomo_qa.yaml`](benchmark/locomo/config/Locomo_qa.yaml) |
| LongMemEval | Long Context<br/>[`config/reference_long_context_agent.yaml`](config/reference_long_context_agent.yaml) | LongMemEval-S<br/>[`benchmark/memoryagentbench/Accurate_Retrieval/config/LongMemEval/Longmemeval_s.yaml`](benchmark/memoryagentbench/Accurate_Retrieval/config/LongMemEval/Longmemeval_s.yaml) |
| MemoryAgentBench | Long Context<br/>[`config/reference_long_context_agent.yaml`](config/reference_long_context_agent.yaml) | EventQA<br/>[`benchmark/memoryagentbench/Accurate_Retrieval/config/EventQA/Eventqa_full.yaml`](benchmark/memoryagentbench/Accurate_Retrieval/config/EventQA/Eventqa_full.yaml) |
| LongBench-v2 | Embedding RAG<br/>[`config/reference_embedding_rag.yaml`](config/reference_embedding_rag.yaml) | LongBench-v2<br/>[`benchmark/longbench/config/LongBench_v2.yaml`](benchmark/longbench/config/LongBench_v2.yaml) |
| DB-Bench | BM25 RAG<br/>[`config/reference_simple_rag_bm25.yaml`](config/reference_simple_rag_bm25.yaml) | DB-Bench<br/>[`benchmark/lifelongagentbench/db_bench/config/DBBench.yaml`](benchmark/lifelongagentbench/db_bench/config/DBBench.yaml) |

在仓库根目录执行以下命令，即可使用 Long Context 回答一道 EventQA 问题，并在[结果文件](#-输出产物)中查看模型回答和评分。移除 `--max_test_queries_ablation 1` 后，评测范围由数据集配置决定。

```bash
python main.py \
  --agent_config config/reference_long_context_agent.yaml \
  --dataset_config benchmark/memoryagentbench/Accurate_Retrieval/config/EventQA/Eventqa_full.yaml \
  --max_test_queries_ablation 1
```

## 🗂 仓库结构

`main.py` 是统一评测入口。`config/` 保存方法预设，`benchmark/` 提供任务配置和数据加载器，评测数据默认存放在 `datasets/` 下。各方法的实现与适配器主要位于 `methods/` 和 `utils/`，评分与结果汇总由 `evaluation/` 负责。

```text
project-root/
├── main.py                        # 统一的实验入口
├── config/                        # 各记忆方法与参考基线的 YAML 预设
├── benchmark/
│   ├── locomo/                    # LoCoMo 对话问答配置与 JSON 加载器
│   ├── memoryagentbench/          # LongMemEval-S 与其他 MemoryAgentBench 任务的配置和加载器
│   ├── longbench/                 # LongBench-v2 配置与加载器
│   ├── lifelongagentbench/        # DB-Bench 配置与交互式评测程序
│   └── microbenchmarks/           # 模块微基准数据读取接口
├── evaluation/
│   ├── eval_other_utils.py         # 共享的基准指标计算与后处理工具
│   ├── result_aggregation.py       # 按任务和类别汇总评测结果
│   ├── lifelongagentbench/         # DB-Bench 汇总与结果验证
│   └── longmemeval/                # LongMemEval 裁判评分与检索召回分析
├── methods/                        # 按记忆架构分组的方法实现与适配器
│   ├── embedding_rag/              # 稠密检索参考基线
│   ├── memagent/  mem0/  memochat/ # 序列上下文架构
│   ├── a_mem/  cognee/  graph_rag/  hipporag/  memoryos/  memtree/  raptor/  zep/  zep_local/ # 结构拓扑架构
│   └── everos/  clickhouse_loom/  letta/  lightmem/  memorag/  self_rag/  simplemem/  MemOS/ # 多范式混合架构
├── utils/                          # 公共工具及 Long Context、BM25 RAG 基线实现
├── requirements.txt               # 按方法组织的默认依赖清单
├── environment.yml                # 可复现的默认 Linux/CUDA 环境
├── environment-memos.yml          # MemOS 兼容环境
└── environment-memorag.yml        # MemoRAG 的 GPU 环境及编译依赖
```


## 🧠 方法概览

比较记忆方法时，可以先选用 Long Context、Embedding RAG 或 BM25 RAG 建立参考基线，再按记忆组织方式选择序列上下文、结构拓扑或多范式混合架构。下表列出全部 23 种预设，配置文件均位于 `config/` 下。

| 分类 | 方法 | 预设文件 | 实现位置 | 方法特点 |
| --- | --- | --- | --- | --- |
| 参考基线 | Long Context | `reference_long_context_agent.yaml` | `utils/agent.py` | 直接基于给定的长上下文作答，无需外部记忆库 |
| 参考基线 | Embedding RAG | `reference_embedding_rag.yaml` | `methods/embedding_rag/embedding_retriever.py` | 通过向量相似度检索与问题相关的文本片段 |
| 参考基线 | BM25 RAG | `reference_simple_rag_bm25.yaml` | `utils/agent.py` | 使用 BM25 按查询词与文本的匹配程度排序 |
| 序列上下文架构 | MemAgent | `sequential_memagent.yaml` | `methods/memagent/` | 循环式序列记忆基线 |
| 序列上下文架构 | Mem0 | `sequential_mem0.yaml` | `methods/mem0/source/mem0/` | 带有持久化结构化状态的序列记忆存储 |
| 序列上下文架构 | MemoChat | `sequential_memochat.yaml` | `methods/memochat/memochat_adapter.py` | 带有滚动摘要的序列对话记忆 |
| 结构拓扑架构 | Cognee | `topological_cognee.yaml` | `methods/cognee/source/cognee/` | 图结构记忆运行时 |
| 结构拓扑架构 | Zep Local | `topological_zep_local.yaml` | `methods/zep_local/main.py` | 使用 Graphiti 和 Neo4j 在本地构建和查询记忆图谱 |
| 结构拓扑架构 | MemTree | `topological_memtree.yaml` | `methods/memtree/memtree_adapter.py` | 带溯源信息的树状记忆组织 |
| 结构拓扑架构 | MemoryOS | `hybrid_memoryos.yaml` | `methods/memoryos/memoryos_adapter.py` | 按片段和页面分层组织记忆 |
| 结构拓扑架构 | A-MEM | `hybrid_a_mem.yaml` | `methods/a_mem/a_mem_adapter.py` | 通过笔记间的链接扩展检索 |
| 结构拓扑架构 | GraphRAG | `topological_graph_rag.yaml` | `methods/graph_rag/graph_rag.py` | 基于结构化图的检索基线 |
| 结构拓扑架构 | HippoRAG | `topological_hippo_rag_v2_openai.yaml` | `methods/hipporag/` | 结合事实检索和段落相似度，通过个性化 PageRank 对结果重排序 |
| 结构拓扑架构 | RAPTOR | `topological_raptor.yaml` | `methods/raptor/raptor.py` | 分层聚类并摘要的检索基线 |
| 结构拓扑架构 | Zep | `topological_zep.yaml` | `methods/zep/zep.py` | 云端图记忆集成 |
| 多范式混合架构 | Letta | `hybrid_letta.yaml` | `utils/agent.py` | 通过仓库内置的 Letta 运行时管理智能体状态 |
| 多范式混合架构 | LightMem | `hybrid_lightmem.yaml` | `methods/lightmem/lightmem_adapter.py` | 分层的记忆构建与检索 |
| 多范式混合架构 | SimpleMem | `hybrid_simplemem.yaml` | `methods/simplemem/simplemem_adapter.py` | 语义、关键词、结构化检索的混合方案 |
| 多范式混合架构 | MemOS | `hybrid_memos.yaml` | `methods/MemOS/source/src/` | 通过 MemOS 的记忆单元管理信息写入与检索 |
| 多范式混合架构 | EverOS | `hybrid_everos.yaml` | `methods/everos/everos_adapter.py` | 将对话片段写入外部记忆服务，按问题检索相关记忆 |
| 多范式混合架构 | [ClickHouse Loom](https://github.com/ClickHouse/loom) | `hybrid_clickhouse_loom.yaml` | [`methods/clickhouse_loom/`](methods/clickhouse_loom/README.md) | 将对话片段保存在自托管的 ClickHouse 服务器上，使用混合检索查找相关记忆 |
| 多范式混合架构 | Self-RAG | `hybrid_self_rag.yaml` | `methods/self_rag/self_rag.py` | 按需检索文档，评估文档相关性及其对候选回答的支持程度 |
| 多范式混合架构 | MemoRAG | `hybrid_memo_rag.yaml` | `methods/memorag/` | 面向长上下文、依赖缓存的检索流水线 |


## 📊 基准测试概览

评测对话记忆时，可用 LoCoMo 检验智能体能否整合分散在多轮对话中的证据，也可用 LongMemEval-S 检验它在事实发生变化后能否给出最新答案。评测智能体能否将先前经验用于后续操作时，可选用 DB-Bench 的连续数据库任务。

| 工作负载 | 任务类型 | 评测内容 | 任务配置 |
| --- | --- | --- | --- |
| LoCoMo | 长对话问答 | 在长对话中检索并整合证据，回答单跳、多跳、时间推理和开放域问题 | [LoCoMo QA](benchmark/locomo/config/Locomo_qa.yaml) |
| LongMemEval | 跨会话记忆 | 在多次会话中积累记忆，检验事实回忆、时间推理和知识更新能力 | [LongMemEval-S](benchmark/memoryagentbench/Accurate_Retrieval/config/LongMemEval/Longmemeval_s.yaml) |
| MemoryAgentBench | 检索、冲突消解与学习 | 分别通过事件问答、事实整合和意图分类评测检索准确性、冲突消解和上下文学习能力 | [EventQA](benchmark/memoryagentbench/Accurate_Retrieval/config/EventQA/Eventqa_full.yaml) · [FactConsolidation](benchmark/memoryagentbench/Conflict_Resolution/config/Factconsolidation_mh_6k.yaml) · [Banking77](benchmark/memoryagentbench/Test_Time_Learning/config/ICL/ICL_banking77.yaml) |
| LongBench-v2 | 长上下文推理 | 按上下文长度和题目难度比较选择题作答准确率 | [LongBench-v2](benchmark/longbench/config/LongBench_v2.yaml) |
| DB-Bench | 交互式数据库操作 | 在多轮 SQL 交互后核验查询结果和 MySQL 数据库状态 | [DB-Bench](benchmark/lifelongagentbench/db_bench/config/DBBench.yaml) |

LongMemEval-S 与 EventQA 等任务共用一份 MemoryAgentBench 数据，使用不同的 YAML 配置即可切换任务。数据来源和版本见[基准指南](benchmark/README.md#table-of-contents)。若要研究单个记忆模块，请参阅[微基准数据与评测流程](benchmark/README.md#microbenchmarks)。

## ⚙ 配置约定

方法预设决定智能体调用的模型、服务端点和检索参数，数据集配置则决定评测输入和任务范围。修改 `config/` 下的预设时，请根据所选方法核对以下常用字段。

| 方法配置字段 | 用途 |
| --- | --- |
| `provider` | 对话模型后端类型，默认预设中通常为 `openai_compatible` |
| `model` | 对话模型在服务端的名称或标识 |
| `base_url` | 对话模型服务的端点 |
| `embedding_provider` | 当方法使用向量检索时，生成嵌入所用的后端类型 |
| `embedding_model` | 嵌入模型的名称或路径，具体取决于所用后端 |
| `embedding_base_url` | 嵌入模型服务的端点 |
| `*_api_key_env` | 运行时用于解析 API 密钥的环境变量名 |
| `retrieve_num` | 启用检索的方法所使用的检索深度或 top-`k` |

部分方法另有专用端点。LightMem 使用 `lightmem_base_url`，A-MEM 分别通过 `a_mem_base_url` 和 `a_mem_embedding_base_url` 指定对话与嵌入服务，Zep Local 可通过 `zep_local_answer_base_url` 单独指定生成回答的服务。


## 📦 输出产物

批量问答任务将每道题的模型回答和评分写入结果 JSON，并在同一文件中汇总指标。DB-Bench 按任务顺序记录交互结果，恢复运行时还会校验运行清单和已有记录。下表列出两类评测的默认输出位置。

| 产物类型 | 默认位置 | 说明 |
| --- | --- | --- |
| 结果 JSON | `results/outputs/<model>/<dataset>/<name_tag>_results.json` | 主要评测输出，包含指标、查询级记录以及汇总字段 |
| Agent 状态 | `results/agents/` | 持久化的 Agent 记忆、检索缓存与方法特定的状态 |
| DB-Bench 运行目录 | `results/lifelongagentbench/db_bench/<agent>/` | 有序预测、运行清单、汇总、日志和方法状态 |
| 运行日志 | 控制台 | DB-Bench 还会将日志写入运行目录下的 `run.log`，其他方法的日志文件位置取决于各自的配置 |

**默认目录结构**

```text
results/
├── outputs/                                     # 按模型与数据集分组的评测输出
│   └── <model>/                                 # 按模型或方法预设分组
│       └── <dataset>/                           # 按评测任务分组
│           └── <name_tag>_results.json          # 包含指标与记录的主结果文件
├── agents/                                      # 持久化的 Agent 状态和检索缓存
│   └── <model_or_method>/                       # 按模型或方法分组
└── lifelongagentbench/db_bench/<agent>/         # DB-Bench 清单、JSONL 记录、汇总和状态
    └── run.log                                  # DB-Bench 运行日志
```

**自定义输出目录**

为便于分别保存多次实验的结果，可以通过 `--artifact_root` 为每次运行指定不同的根目录。以下命令将 EventQA 结果写入 `/path/to/artifacts/outputs/`，该目录下仍按模型和任务组织文件。

```bash
python main.py \
  --agent_config config/reference_long_context_agent.yaml \
  --dataset_config benchmark/memoryagentbench/Accurate_Retrieval/config/EventQA/Eventqa_full.yaml \
  --artifact_root /path/to/artifacts
```

## 🤔 常见问题

<details>
<summary><b>数据集是否随仓库一起提供？</b></summary>
<br/>
评测数据通过 <code>MemoryData-Evaluation.zip</code> 单独发布，涵盖五项工作负载和四项模块微基准。请按<a href="#第三步准备数据集">第三步</a>解压并配置数据。
</details>

<details>
<summary><b>切换方法或数据集时需要重新安装依赖吗？</b></summary>
<br/>
如果两次运行使用同一个 Conda 环境，通常无需重新安装依赖。切换方法前，请检查新预设依赖的模型服务和外部存储是否可用。使用 MemOS 或 MemoRAG 时，请分别激活 <code>memorydata-memos</code> 或 <code>memorydata-memorag</code> 环境。
</details>

<details>
<summary><b>支持哪些模型提供商？</b></summary>
<br/>
多数预设支持兼容 OpenAI API 的对话服务和嵌入服务。其他后端的支持情况因方法而异，请根据所选预设配置服务端点和密钥环境变量，具体字段见<a href="#-配置约定">配置约定</a>。
</details>

<details>
<summary><b>如何重新运行实验或重试失败的任务？</b></summary>
<br/>
批量评测时，<code>--force</code> 会删除已保存的结果、重建本地 Agent 状态，并重置方法支持的外部存储状态。如果只想在恢复评测时重试失败的查询，请使用 <code>--retry_failed_queries</code>。<br/><br/>DB-Bench 按任务顺序恢复进度，不支持上述两个参数。直接重新运行原命令即可重试末尾失败的任务，如需从头开始，请指定新的 <code>--artifact_root</code>。
</details>


## 📒 引用

如果该基准套件对你的研究有帮助，请引用：

```bibtex
@article{zhoumemorydata2026,
    title={Are We Ready For An Agent-Native Memory System?},
    author={Wei Zhou and Xuanhe Zhou and Shaokun Han and Hongming Xu and Guoliang Li and Zhiyu Li and Feiyu Xiong and Fan Wu},
    year={2026},
    journal={arXiv preprint arXiv:2606.24775},
    url={https://arxiv.org/abs/2606.24775}
}
```
