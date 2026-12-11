# 掌柜智库 · RAG 智能知识库系统

> 基于 **LangGraph + BGE-M3 + Milvus** 的企业级 RAG 系统：支持 PDF/Markdown 文档自动导入、多路召回检索与 SSE 流式问答。

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.141-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C)
![Milvus](https://img.shields.io/badge/Milvus-2.x-00A1EA)
![CI](https://github.com/0721master-yhs/RAG_Agent/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/License-MIT-yellow)

**🌐 在线体验**：[Demo](https://0721master-yhs.github.io/RAG_Agent/demo/chat.html) ｜ **📚 文档**：[架构设计](docs/architecture.md) · [API 参考](docs/api.md) · [部署运维](docs/deployment.md) ｜ **📖 文档站**：<https://0721master-yhs.github.io/RAG_Agent/>

---

## 目录

- [界面预览](#界面预览)
- [项目简介](#项目简介)
- [功能特性](#功能特性)
- [系统架构](#系统架构)
- [核心流程](#核心流程)
- [关键设计与实现](#关键设计与实现)
- [目录结构](#目录结构)
- [快速开始](#快速开始)
- [接口文档](#接口文档)
- [配置说明](#配置说明)
- [数据存储](#数据存储)
- [开发与质量检查](#开发与质量检查)
- [常见问题](#常见问题)
- [相关文档](#相关文档)
- [Roadmap](#roadmap)

---

## 界面预览

**智能问答页**（`/chat.html`）——支持 SSE 流式输出，检索过程以「阶段进度」实时展示，答案附带来源引用：

![掌柜智库 · 智能问答页](docs/images/chat-preview.png)

**文档导入页**（`/import`）——拖拽上传 PDF / Markdown，后台异步执行导入图，页面轮询展示各节点进度：

![掌柜智库 · 文档导入页](docs/images/import-preview.png)

---

## 项目简介

掌柜智库是一个面向**产品文档**场景的智能知识库系统。用户可以上传 PDF / Markdown 文档，系统自动完成解析、图片语义提取、智能切分、商品名识别、混合向量化并写入 Milvus；用户用自然语言提问时，系统通过**向量检索 + HyDE 检索 + 联网搜索**三路并行召回，RRF 融合后用 Reranker 精排，最后由大模型流式生成带引用的答案。

核心价值：

| 能力 | 说明 |
| --- | --- |
| 📥 文档智能导入 | PDF/Markdown 自动解析、图片描述提取、智能切分、向量化入库 |
| 🔍 语义检索 | BGE-M3 混合向量（稠密 + 稀疏），兼顾语义理解与型号/术语精确匹配 |
| 🧭 多路召回融合 | 向量检索、HyDE 假设文档检索、MCP 联网搜索三路并行 + RRF 融合 |
| ⚡ 流式响应 | SSE 实时推送节点进度与答案增量，体验对齐 ChatGPT |
| 💬 多轮记忆 | MongoDB 保存会话历史，支持指代消解与历史商品名回填 |

---

## 功能特性

- **双服务架构**：导入服务（默认 `:8080`）与查询服务（默认 `:8001`）独立部署、互不阻塞
- **七个导入阶段**：类型判断 → PDF→Markdown → 图片语义化 → 智能切分 → 商品名识别 → 批量向量化 → Milvus 入库
- **七个查询阶段**：商品名确认 → 三路并行检索 → RRF 融合 → 重排序（断崖截断）→ 答案生成
- **四级置信度路由**：商品名模糊时返回候选让用户选择，而不是给出错误答案
- **SSE 事件模型**：`ready / progress / delta / final / error / close`，前后端约定清晰
- **工程化封装**：统一日志、任务状态、限流、路径管理、Prompt 模板与配置中心
- **自带前端页面**：导入页 `import.html` 与对话页 `chat.html`，零构建、原生 JS

---

## 系统架构

```mermaid
flowchart TB
    U["浏览器<br/>import.html / chat.html"] -->|HTTP + EventSource| API

    subgraph API["API 层（FastAPI + Uvicorn）"]
        I["导入服务 :8080<br/>/import /upload /status"]
        Q["查询服务 :8001<br/>/query /stream /history"]
    end

    API --> WF

    subgraph WF["工作流层（LangGraph 状态图）"]
        G1["导入图<br/>entry → pdf2md → md_img<br/>→ split → item_name → embed → milvus"]
        G2["查询图<br/>item_confirm → 三路检索<br/>→ rrf → rerank → answer"]
    end

    WF --> DB

    subgraph DB["存储层"]
        V[("Milvus<br/>向量库")]
        M[("MongoDB<br/>会话历史")]
        O[("MinIO<br/>原始文件 / 图片")]
    end

    WF --> LLM["通义千问<br/>qwen-flash / qwen3-vl-flash"]
    WF --> RM["本地模型<br/>BGE-M3 / BGE-Reranker"]
```

### 技术选型

| 类别 | 技术 | 选型理由 |
| --- | --- | --- |
| 后端框架 | FastAPI + Uvicorn | 异步高性能，原生支持 SSE 流式响应 |
| 工作流编排 | LangGraph + LangChain | 状态管理清晰、条件路由、并行节点、可打印流程图 |
| 大语言模型 | 通义千问 `qwen-flash` | 中文能力强、函数调用稳定、OpenAI 兼容接口 |
| 多模态模型 | `qwen3-vl-flash` | 为文档图片生成语义描述 |
| 向量模型 | BGE-M3（稠密 + 稀疏） | 一个模型同时产出语义向量与词权重，支持混合检索 |
| 重排序模型 | BGE-Reranker（`bge-reranker-large`） | Cross-Encoder 精排，提升 Top-K 准确率 |
| 向量数据库 | Milvus | 支持稠密+稀疏混合检索，性能好 |
| 文档数据库 | MongoDB | 存储多轮会话历史与商品名 |
| 对象存储 | MinIO | 存储原始文档与文档图片 |
| 文档解析 | MinerU | 复杂版式 PDF 转 Markdown，保留表格/公式/图片 |
| 前端 | 原生 HTML + JS + EventSource | 轻量、零构建，SSE 原生支持 |

---

## 核心流程

### 一、文档导入（7 个阶段）

```mermaid
flowchart LR
    A["node_entry<br/>文档类型判断"] -->|PDF| B["node_pdf_to_md<br/>MinerU 解析"]
    A -->|Markdown| C["node_md_img<br/>图片语义化"]
    B --> C
    C --> D["node_document_split<br/>智能切分"]
    D --> E["node_item_name_recognition<br/>商品名识别"]
    E --> F["node_bge_embedding<br/>混合向量化"]
    F --> G["node_import_milvus<br/>批量入库"]
```

| 阶段 | 节点 | 关键实现 |
| --- | --- | --- |
| 1 | `node_entry` | 按扩展名分流（PDF / MD），初始化任务与输出目录 |
| 2 | `node_pdf_to_md` | 调用 MinerU 将 PDF 转为 Markdown，保留结构 |
| 3 | `node_md_img` | 扫描图片引用 → 提取上下文 → VLM 生成描述 → 上传 MinIO → 回填远程 URL + 描述 |
| 4 | `node_document_split` | 按 1–6 级标题切分，超长递归切分（`max 2000`、`overlap 100`），过短合并（`< 500`），注入 `title / parent_title / file_title / part` 元数据 |
| 5 | `node_item_name_recognition` | 取前 K 个 chunk 交 LLM 识别商品名 → 向量化 → 写入商品名集合 → 回填 `item_name` |
| 6 | `node_bge_embedding` | `item_name + content` 拼接后批量编码，生成 dense + sparse 混合向量 |
| 7 | `node_import_milvus` | 确保集合与索引存在 → 分批插入 → 回填 `chunk_id` |

### 二、知识问答（7 个阶段）

```mermaid
flowchart LR
    S["node_item_name_confirm<br/>商品名确认"] -->|置信度不足：返回澄清| ANS["node_answer_output<br/>答案生成"]
    S -->|确认| M1["node_search_embedding<br/>混合向量检索"]
    S --> M2["node_search_embedding_hyde<br/>HyDE 检索"]
    S --> M3["node_web_search_mcp<br/>MCP 联网搜索"]
    M1 --> R["node_rrf<br/>RRF 融合"]
    M2 --> R
    M3 --> R
    R --> RR["node_rerank<br/>重排序 + 断崖截断"]
    RR --> ANS
```

| 阶段 | 节点 | 关键实现 |
| --- | --- | --- |
| 1 | `node_item_name_confirm` | LLM 提取商品名 + 问题改写 → Milvus 向量对齐 → 评分分级路由，并写入会话历史 |
| 2 | `node_search_embedding` | 问题向量化（dense+sparse），按商品名过滤做混合检索 |
| 3 | `node_search_embedding_hyde` | LLM 生成假设答案，与问题拼接后再检索，提升模糊问题召回 |
| 4 | `node_web_search_mcp` | 通过 MCP（DashScope WebSearch）补充知识库外的实时信息 |
| 5 | `node_rrf` | `score = Σ w_i / (k + rank_i)`，`k = 60`，多路权重默认 1.0，按 `chunk_id` 去重累加 |
| 6 | `node_rerank` | Cross-Encoder 打分排序，断崖检测动态截断（最多 10 条、最少 1 条） |
| 7 | `node_answer_output` | 组装 Prompt（历史 + 资料 + 商品信息，预算 12000 字符）→ 流式生成 → 提取图片 → 落库历史 |

---

## 关键设计与实现

### 1. BGE-M3 混合向量

- **稠密向量**：1024 维浮点，表达语义，能匹配同义词/近义词
- **稀疏向量**：词袋权重（类 BM25），精确匹配型号、专有名词
- 二者由同一模型一次编码产出，Milvus 侧用 `WeightedRanker` 融合（默认各占 50%）
- 示例：「RS-12 万用表」——稀疏向量锁定 `RS-12`，稠密向量理解「万用表」

> 注意：`EMBEDDING_DIM` 必须与所用向量模型的稠密维度一致（BGE-M3 为 1024）。

### 2. 商品名两级过滤（防误判）

LLM 提取商品名可能把「万用表测量电阻」误判为商品名，因此加了两级对齐：

```text
LLM 提取 → Milvus 向量对齐 → 评分对齐
  score > 0.85        → confirmed（直接确认）
  0.6 < score ≤ 0.85  → options（让用户选择）
  score ≤ 0.6         → 丢弃
```

### 3. RRF 融合

```text
score(d) = Σ  weight_i / (k + rank_i(d))      # k = 60
```

只依赖排名、不依赖分数分布，对异常值不敏感；同一文档多路命中会累加得分，天然起到去重与加权作用。

### 4. 断崖检测截断

精排结果按分数降序后，从第 3 条起逐对检查相邻分差：

- 绝对差 ≥ `0.5` 或相对差 ≥ `25%` → 判定出现断崖，就地截断
- 硬约束：最多 `10` 条，最少 `1` 条

相比固定 Top-K，能自适应分数分布，避免低分文档混入。

### 5. 智能文档切分

1. 按 Markdown 标题层级（1–6 级）做语义粗切
2. 超长章节用 `RecursiveCharacterTextSplitter` 递归切分（`chunk_overlap = 100`）
3. 过短章节按父标题贪心合并
4. 每个 chunk 注入标题链路等元数据，便于溯源与引用

### 6. Prompt 字符预算

检索资料按相关度依次累加，超过 `MAX_CONTEXT_CHARS = 12000` 即停止追加，避免超出模型上下文导致截断或报错。

### 7. SSE 流式通信

```text
前端 POST /query(is_stream=true) → 立即返回 session_id
前端 GET  /stream/{session_id}   → 建立 SSE 长连接
后端：ready → progress（节点进度）→ delta（逐字增量）→ final（完整答案 + 图片）→ close
```

- 事件经 `queue.Queue` 中转，生成器用 `run_in_executor` 取事件，避免阻塞事件循环
- `finally` 中清理队列，防止内存泄漏；客户端断开时通过 `request.is_disconnected()` 退出

### 8. 稳定性与工程化

- **模型单例**：BGE-M3 / Reranker 懒加载 + 线程锁，避免并行节点重复加载与 torch 竞态
- **限流**：双端队列控制并发 LLM 调用，防止 API 限流
- **容错**：LLM 返回 JSON 解析失败时清洗重试；商品名确认失败降级为澄清选项
- **任务状态**：统一的 `task_utils` 维护 `pending/processing/completed/failed` 与节点进度
- **延迟回填**：多轮对话后才明确商品名时，批量回填历史记录中为空的 `item_names`

---

## 目录结构

```text
RAG_Agent/
├── app/
│   ├── clients/                 # Milvus / MinIO / MongoDB / Neo4j 客户端封装
│   ├── conf/                    # 配置中心（统一从 .env 读取）
│   ├── core/                    # 日志、Prompt 加载
│   ├── import_process/          # 📥 文档导入链路
│   │   └── agent/
│   │       ├── api/             # 导入服务（FastAPI，:8080）
│   │       ├── nodes/           # 6 个导入节点
│   │       ├── page/            # import.html 导入页面
│   │       ├── main_graph.py    # 导入工作流图
│   │       └── state.py         # 导入图状态定义
│   ├── query_process/           # 🔍 检索问答链路
│   │   ├── agent/
│   │   │   ├── nodes/           # 8 个查询节点
│   │   │   ├── main_graph.py    # 查询工作流图
│   │   │   └── state.py         # 查询图状态定义
│   │   ├── api/query_server.py  # 查询服务（FastAPI，:8001）
│   │   └── page/chat.html       # 对话页面
│   ├── lm/                      # BGE-M3 向量、Reranker、LLM 封装
│   ├── utils/                   # SSE、任务状态、限流、路径、格式化等工具
│   ├── tool/                    # 模型下载脚本
│   └── test/                    # 图流程测试
├── prompts/                     # 提示词模板（.prompt）
├── .env.example                 # 环境变量模板
├── pyproject.toml               # 依赖与项目元数据
└── uv.lock                      # 锁定版本
```

---

## 快速开始

### 环境要求

| 依赖 | 版本 / 说明 |
| --- | --- |
| Python | 3.12+ |
| 包管理 | [uv](https://docs.astral.sh/uv/) |
| Milvus | 2.x（默认 `host.docker.internal:19530`） |
| MongoDB | 4.x+（会话历史） |
| MinIO | 任意版本（原始文件 / 文档图片） |
| MinerU | PDF 解析（可用本地模型或 API） |
| DashScope | 通义千问 API Key + MCP WebSearch 权限 |
| 硬件 | CPU 可跑（`BGE_DEVICE=cpu`），有 GPU 更快 |

### 1. 安装依赖

```bash
git clone https://github.com/0721master-yhs/RAG_Agent.git
cd RAG_Agent

uv sync                 # 按 uv.lock 创建 .venv 并安装依赖
# 或
uv venv && uv pip install -e .
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，至少填写：OPENAI_API_KEY / MILVUS_URL / MONGO_URL / MINIO_* / BGE_M3_PATH
```

> `.env` 已被 `.gitignore` 忽略，**请勿提交任何密钥**。

### 3. 下载本地模型

```bash
python app/tool/download_bgem3.py       # BGE-M3 向量模型
python app/tool/download_reranker.py    # BGE-Reranker 重排模型
```

模型下载后把路径写入 `.env` 的 `BGE_M3_PATH` 与 `BGE_RERANKER_LARGE`。

### 4. 启动服务

```bash
# 导入服务（文档上传 + 导入流水线）：http://127.0.0.1:8080/import
python -m app.import_process.agent.api.import_server_v2

# 查询服务（检索问答 + SSE）：http://127.0.0.1:8001/chat.html
python -m app.query_process.api.query_server
```

> 请在**项目根目录**执行，`app.*` 为顶层包；也可用 `uvicorn --app-dir . app.query_process.api.query_server:app` 启动。

### 5. 验证

```bash
curl http://127.0.0.1:8001/health
# {"status":"ok"}
```

浏览器打开：

- 导入页面：<http://127.0.0.1:8080/import>
- 问答页面：<http://127.0.0.1:8001/chat.html>
- 接口文档：`http://127.0.0.1:8080/docs`、`http://127.0.0.1:8001/docs`

---

## 接口文档

### 导入服务（`:8080`）

| 方法 | 路径 | 说明 | 关键参数 |
| --- | --- | --- | --- |
| GET | `/import` | 返回导入页面 HTML | — |
| POST | `/upload` | 上传 PDF/MD，落盘并异步启动导入图 | `files`（multipart，支持多文件） |
| GET | `/status/{task_id}` | 查询导入任务状态 | 返回 `status / done_list / running_list / error` |

上传响应示例：

```json
{
  "code": 200,
  "message": "完成了文件上传，并开启了异步任务！文件数量为: 1",
  "task_ids": ["0f3c...-b2a1"],
  "rejected": []
}
```

### 查询服务（`:8001`）

| 方法 | 路径 | 说明 | 关键参数 |
| --- | --- | --- | --- |
| GET | `/health` | 健康检查 | — |
| GET | `/chat.html` | 返回对话页面 | — |
| POST | `/query` | 发起问答（同步 / 异步流式） | `query`、`session_id`、`is_stream` |
| GET | `/stream/{session_id}` | 建立 SSE 长连接 | `text/event-stream` |
| GET | `/status/{task_id}` | 查询任务状态（兼容轮询） | 返回 `answer / error` 等 |
| GET | `/history/{session_id}` | 获取最近会话历史 | — |
| DELETE | `/history/{session_id}` | 清空会话历史 | — |

**模式 A：流式问答**

```text
POST /query {"query":"RS-12 怎么测电压？","session_id":"abc","is_stream":true}
  → {"session_id":"abc","message":"本次查询处理中...."}

GET  /stream/abc  (EventSource)
  event: ready
  event: progress  {"node":"node_item_name_confirm", ...}
  event: delta     {"text":"首"}
  event: final     {"answer":"...","image_urls":[...]}
  event: __close__
```

**模式 B：同步问答**

```text
POST /query {"query":"...","session_id":"abc","is_stream":false}
  → {"answer":"完整答案","session_id":"abc","message":"本次查询处理完毕！","done_list":[]}
```

**模式 C：文件导入（轮询）**

```text
POST /upload            → {"task_ids":["t1"]}
GET  /status/t1 (每 2s)  → {"status":"processing","done_list":["upload_file"],"running_list":["node_pdf_to_md"]}
```

---

## 配置说明

所有配置集中在 `.env`，由 `app/conf/*` 读取。完整键名见 [`.env.example`](.env.example)。

| 分组 | 变量 | 说明 |
| --- | --- | --- |
| 模型服务 | `OPENAI_API_KEY` / `OPENAI_BASE_URL` | DashScope OpenAI 兼容接口地址与密钥 |
| | `LLM_DEFAULT_MODEL` / `LLM_DEFAULT_TEMPERATURE` | 默认对话模型与温度（建议 0） |
| | `VL_MODEL` | 图片理解模型 |
| 向量模型 | `BGE_M3_PATH` / `BGE_M3` / `BGE_DEVICE` / `BGE_FP16` | BGE-M3 本地路径与推理设备 |
| 重排模型 | `BGE_RERANKER_LARGE` / `BGE_RERANKER_DEVICE` / `BGE_RERANKER_FP16` | Reranker 路径与设备 |
| Milvus | `MILVUS_URL` / `EMBEDDING_DIM` / `MILVUS_METRIC_TYPE` / `MILVUS_MIN_COSINE_SCORE` | 连接串、向量维度、度量方式、相似度阈值 |
| | `CHUNKS_COLLECTION` / `ITEM_NAME_COLLECTION` / `ENTITY_NAME_COLLECTION` | 三类集合名 |
| MongoDB | `MONGO_URL` / `MONGO_DB_NAME` | 会话历史库 |
| MinIO | `MINIO_ENDPOINT` / `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` / `MINIO_BUCKET_NAME` / `MINIO_IMG_DIR` / `MINIO_SECURE` | 对象存储 |
| MinerU | `MINERU_MODEL_SOURCE` / `MINERU_API_TOKEN` / `MINERU_BASE_URL` | PDF 解析方式与凭据 |
| 模型缓存 | `MODELSCOPE_CACHE` / `HF_HOME` / `MODELSCOPE_OFFLINE` | 加速与离线加载 |
| 路径 | `MD_ROOT_DIR` | Markdown 中间产物目录 |
| 日志 | `LOG_CONSOLE_ENABLE` / `LOG_CONSOLE_LEVEL` / `LOG_FILE_ENABLE` / `LOG_FILE_LEVEL` / `LOG_FILE_RETENTION` | 控制台与文件日志 |
| Neo4j（可选） | `NEO4J_URI` / `NEO4J_DATABASE` / `NEO4J_USERNAME` / `NEO4J_PASSWORD` | 知识图谱扩展预留 |

---

## 数据存储

| 存储 | 集合 / 桶 | 用途 |
| --- | --- | --- |
| Milvus | `kb_chunks` | 文档切片 + 稠密/稀疏向量 + 元数据 |
| Milvus | `kb_item_names` | 商品名及其向量（用于两级对齐） |
| Milvus | `kb_graph_entity_names` | 图谱实体名（扩展用） |
| MongoDB | `kb002` 库 | 会话历史、`item_names`、答案记录 |
| MinIO | `knowledge-base-files` | 原始 PDF/MD 与文档图片（`/upload-images`） |

---

## 开发与质量检查

仓库自带 GitHub Actions（`.github/workflows/ci.yml`），push / PR 时执行：

| Job | 内容 |
| --- | --- |
| Ruff 静态检查 | `uvx ruff check .`，配置见 `pyproject.toml` 的 `[tool.ruff]`（只启用 `E4/E7/E9/F`，忽略星号导入相关规则） |
| Python 语法检查 | `python -m compileall -q app` |

本地等价命令：

```bash
uvx ruff check .            # 静态检查
python -m compileall -q app # 语法编译
```

> CI 不做 `import` 检查：项目依赖 `torch` / `flagembedding` / `magic-pdf`，安装体积达数 GB；且 `app/clients` 在导入期会连接 MinIO/Milvus，不适合在无服务的 CI 环境执行。需要端到端验证时请在本地起依赖后运行。

---

## 常见问题

**Q：Milvus 连接失败？**
检查 `.env` 的 `MILVUS_URL`。若 Milvus 在 Docker 中而服务在宿主机，用 `host.docker.internal:19530` 或宿主机 IP 均需确认端口映射 `19530` 已暴露。

**Q：首次导入很慢？**
首轮会加载 BGE-M3 与 Reranker 本地权重（CPU 上尤其明显），之后走单例复用。开启 `BGE_FP16=1` 且有 GPU 时可显著加速。

**Q：MinerU 解析报错 / 需要登录？**
`MINERU_MODEL_SOURCE=modelscope` 使用本地模型；若走云端 API，需配置 `MINERU_API_TOKEN` 与 `MINERU_BASE_URL`。

**Q：模型下载慢？**
`uv` 装依赖可配国内镜像；模型可用 `app/tool/download_*.py`（基于 ModelScope）下载，并设置 `MODELSCOPE_CACHE`。

**Q：为什么检索不到刚导入的文档？**
确认导入任务 `status` 为 `completed`，且查询时的商品名与入库时识别出的商品名一致（可在 Milvus 的 `kb_item_names` 中核对）。

**Q：如何把服务暴露到局域网？**
导入服务支持 `IMPORT_SERVER_HOST` / `IMPORT_SERVER_PORT` 环境变量；查询服务当前在 `__main__` 中固定 `127.0.0.1:8001`，如需外部访问请改为 `0.0.0.0` 并配置 Nginx 反向代理。

---

## Roadmap

- [ ] Redis 缓存热门问答，降低重复检索与 LLM 开销
- [ ] 长对话摘要（替代简单裁剪），提升多轮体验
- [ ] 检索效果评估集（Recall / Precision / MRR / 答案质量）
- [ ] 按商品名对 Milvus 分区，加速检索
- [ ] OpenTelemetry 分布式追踪 + 指标看板
- [ ] A/B 测试框架，对比不同检索策略
- [ ] Docker Compose 一键启动（Milvus / MongoDB / MinIO / 双服务）

---

## 相关文档

| 文档 | 内容 |
| --- | --- |
| [系统架构与工作流](docs/architecture.md) | 分层结构、两条工作流的节点契约、状态字段、Milvus Schema、关键算法、SSE 时序 |
| [HTTP API 参考](docs/api.md) | 导入/查询服务全部接口、SSE 事件格式、调用示例与错误处理 |
| [部署与运维](docs/deployment.md) | 依赖准备、环境变量、Nginx/进程管理、多 worker 注意事项、故障排查 |
| [在线 Demo](https://0721master-yhs.github.io/RAG_Agent/demo/chat.html) | 真实前端 + 模拟 SSE 的可交互演示 |
| [文档站首页](https://0721master-yhs.github.io/RAG_Agent/) | 上述文档的统一入口 |

---

## 说明

- 本项目为课程实战项目的工程实现与二次整理，代码中的节点、配置项与接口均以仓库为准。
- 仓库未附带数据集与模型权重：`doc/`、`whisper-small/`、`.venv/`、`output/`、`logs/` 等均被 `.gitignore` 排除。
- 许可证：MIT，见 [LICENSE](LICENSE)。
