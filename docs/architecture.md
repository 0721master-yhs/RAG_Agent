---
title: 系统架构与工作流
---

# 系统架构与工作流

本文说明掌柜智库的分层结构、两条工作流的节点契约、状态字段、向量库 Schema 与关键算法实现。概览性介绍见仓库 README。

## 1. 分层结构

```text
┌──────────────────────────────────────────────────────────────┐
│ 展示层   chat.html（问答） / import.html（导入）              │
│         原生 HTML + JS，SSE / 轮询                            │
└───────────────────────────┬──────────────────────────────────┘
                            │ HTTP
┌───────────────────────────▼──────────────────────────────────┐
│ API 层   query_server.py (:8001)   import_server_v2.py (:8080)│
│          FastAPI + CORS + BackgroundTasks                     │
└───────────────────────────┬──────────────────────────────────┘
                            │ 进程内调用
┌───────────────────────────▼──────────────────────────────────┐
│ 工作流层 LangGraph StateGraph                                 │
│   导入图 kb_import_app   entry → pdf2md → md_img → split      │
│                          → item_name → embedding → milvus     │
│   查询图 query_app       item_confirm → 三路召回 → rrf        │
│                          → rerank → answer                    │
└───────────────────────────┬──────────────────────────────────┘
                            │
┌───────────────────────────▼──────────────────────────────────┐
│ 存储与模型层                                                  │
│   Milvus(向量) MongoDB(会话) MinIO(文件/图片)                 │
│   BGE-M3(向量) BGE-Reranker(精排) Qwen(生成/VLM)              │
└──────────────────────────────────────────────────────────────┘
```

设计要点：

- **两条链路相互独立**：导入服务与查询服务是两个 FastAPI 应用，可分别部署、独立扩缩容。
- **图即业务**：所有业务步骤都是 LangGraph 节点，便于单测、复用与可视化（`graph.get_graph().draw_mermaid()`）。
- **状态传递**：节点只读写共享 State，不直接调用兄弟节点，避免隐式耦合。
- **外部依赖注入**：Milvus/Mongo/MinIO/模型客户端均为单例，由 `app/clients` 统一管理。

## 2. 导入工作流

入口：`app/import_process/agent/main_graph.py`，编译产物 `kb_import_app`。

| 节点 | 输入（State 键） | 输出（写回 State） | 失败行为 |
| --- | --- | --- | --- |
| `node_entry` | `task_id`、`local_file_path`、`is_pdf_read_enabled`、`is_md_read_enabled` | `file_title`、`local_dir`、分流标记 | 直接结束流程 |
| `node_pdf_to_md` | `local_file_path` | `md_path`、`md_content` | 记录错误并终止 |
| `node_md_img` | `md_content`、`local_dir` | 图片 URL 回填后的 `md_content` | 单图失败降级，不中断 |
| `node_document_split` | `md_content`、`file_title` | `chunks`（含 title/parent_title/part） | 中断 |
| `node_item_name_recognition` | `chunks` | `item_name`、回填后的 `chunks` | 降级为未知商品 |
| `node_bge_embedding` | `chunks` | 带 `dense_vector`/`sparse_vector` 的 `chunks` | 中断 |
| `node_import_milvus` | `chunks`、`item_name` | 写入 Milvus，回填 `chunk_id` | 中断 |

路由规则：`node_entry` 依据扩展名决定进入 PDF 分支还是 Markdown 分支；Markdown 分支跳过 PDF 解析，直接做图片处理。

## 3. 查询工作流

入口：`app/query_process/agent/main_graph.py`，编译产物 `query_app`。

```text
START → node_item_name_confirm
          ├─ 命中高置信商品名 → 三路并发
          │     node_search_embedding ─┐
          │     node_search_embedding_hyde ─┼→ node_rrf → node_rerank → node_answer_output → END
          │     node_web_search_mcp ─┘
          └─ 商品名模糊/缺失 → 直接 node_answer_output（返回澄清话术）
```

| 节点 | 关键实现 |
| --- | --- |
| `node_item_name_confirm` | LLM 抽取商品名并改写问题 → Milvus 商品名集合做向量对齐 → 评分分级（>0.85 确认 / 0.6–0.85 候选 / <0.6 丢弃）→ 写会话历史 |
| `node_search_embedding` | 问题编码为 dense+sparse，按 `item_name` 过滤做混合检索 |
| `node_search_embedding_hyde` | LLM 生成假设答案，与问题拼接后再检索，提升模糊问题召回 |
| `node_web_search_mcp` | 通过 MCP 调用 DashScope WebSearch 补充外部信息 |
| `node_rrf` | 多路结果按 `chunk_id` 去重累加 `w/(k+rank)`，`k=60` |
| `node_rerank` | Cross-Encoder 打分 → 断崖检测截断（最多 10、最少 1） |
| `node_answer_output` | 组装 Prompt（历史 + 资料 + 商品，预算 12000 字符）→ LLM 流式生成 → 提取图片 → 落库 |

## 4. 状态字段

### ImportGraphState

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `task_id` | str | 任务唯一 ID |
| `local_file_path` / `local_dir` | str | 原始文件与输出目录 |
| `is_pdf_read_enabled` / `is_md_read_enabled` | bool | 分支开关 |
| `file_title` | str | 文件名去扩展名 |
| `md_path` / `md_content` | str | Markdown 路径与全文 |
| `chunks` | list | 切片列表（content + 元数据 + 向量） |
| `item_name` | str | 识别出的商品名 |

### QueryGraphState

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `session_id` | str | 会话 ID |
| `original_query` / `rewritten_query` | str | 原问题 / 改写后问题 |
| `item_names` | list | 确认/候选商品名 |
| `embedding_chunks` | list | 向量检索结果 |
| `hyde_embedding_chunks` | list | HyDE 检索结果 |
| `web_search_docs` | list | 联网搜索结果 |
| `rrf_chunks` | list | RRF 融合结果 |
| `reranked_docs` | list | 精排后 Top-K |
| `prompt` | str | 组装后的提示词 |
| `answer` | str | 最终答案（非空时短路生成） |
| `history` | list | 多轮历史 |
| `is_stream` | bool | 是否流式 |

## 5. 向量库 Schema

集合 `kb_chunks`（名称由 `CHUNKS_COLLECTION` 配置）：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `chunk_id` | INT64（主键，自增） | 切片 ID |
| `file_title` | VARCHAR(65535) | 来源文档 |
| `item_name` | VARCHAR(65535) | 商品名（用于过滤） |
| `content` | VARCHAR(65535) | 切片正文（含标题前缀） |
| `title` / `parent_title` | VARCHAR(65535) | 标题链路，便于溯源 |
| `part` | INT8 | 同一标题下的分片序号 |
| `dense_vector` | FLOAT_VECTOR(1024) | BGE-M3 稠密向量 |
| `sparse_vector` | SPARSE_FLOAT_VECTOR | BGE-M3 稀疏向量 |

索引：`dense_vector` 使用 HNSW/COSINE，`sparse_vector` 使用 `SPARSE_INVERTED_INDEX`（内积）。

其余两类集合：

- `kb_item_names`：商品名 + 向量，用于两级对齐
- `kb_graph_entity_names`：图谱实体名（扩展预留）

## 6. 关键算法

**RRF 融合**

```text
score(d) = Σ_i  weight_i / (k + rank_i(d))        k = 60，默认各权重 1.0
```

只依赖排名，规避不同召回源的分数不可比问题；同一文档多路命中会累加，天然加权。

**断崖检测**

```text
按分数降序，从第 3 条起比较相邻差：
  绝对差 ≥ 0.5 或 相对差 ≥ 25%  → 截断
硬约束：保留条数 ∈ [1, 10]
```

**商品名三级路由**：`>0.85` 直接确认；`0.6–0.85` 返回候选让用户选择；`<0.6` 视为未识别，返回澄清提示。

**文档切分**：Markdown 标题（1–6 级）粗切 → 超长章节递归切分（`overlap=100`）→ 过短章节按父标题合并 → 每个 chunk 注入 `title/parent_title/file_title/part`。

## 7. 流式与并发

```text
客户端 POST /query(is_stream=true)
  ├─ 服务端创建 session 队列，返回 session_id
  ├─ BackgroundTasks 执行 query_app（节点内 push 事件）
客户端 GET /stream/{session_id}
  ├─ ready
  ├─ progress  ← 节点开始/结束
  ├─ delta     ← LLM 增量
  ├─ final     ← 完整答案 + 图片
  └─ __close__
```

生成器通过 `run_in_executor` 读取 `queue.Queue`，不阻塞事件循环；`finally` 清理队列，客户端断开时通过 `request.is_disconnected()` 退出。
