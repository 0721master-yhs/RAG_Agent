---
title: 部署与运维
---

# 部署与运维

## 1. 环境要求

| 项 | 建议 |
| --- | --- |
| 操作系统 | Linux / Windows / macOS 均可，本文以 Linux 为例 |
| Python | 3.12+，包管理使用 [uv](https://docs.astral.sh/uv/) |
| 内存 | ≥ 8 GB（BGE-M3 + Reranker 常驻 CPU 推理） |
| GPU | 可选；`BGE_DEVICE=cuda:0`、`BGE_FP16=1` 可显著加速 |
| 存储 | 模型约 3 GB，文档与图片按业务量预留 |

外部依赖（均可用 Docker 部署）：

| 服务 | 用途 | 默认端口 |
| --- | --- | --- |
| Milvus | 向量库 | 19530 |
| MongoDB | 会话历史 | 27017 |
| MinIO | 原始文件与文档图片 | 9000 / 9001 |
| DashScope | 通义千问（LLM / VLM / MCP 搜索） | 公网 |

## 2. 部署步骤

```bash
git clone https://github.com/0721master-yhs/RAG_Agent.git
cd RAG_Agent

# 1) 安装依赖
uv sync

# 2) 配置环境变量
cp .env.example .env
# 至少填写：OPENAI_API_KEY、MILVUS_URL、MONGO_URL、MINIO_*
# 以及模型路径：BGE_M3_PATH、BGE_RERANKER_LARGE

# 3) 下载本地模型（可选：已有权重可跳过）
python app/tool/download_bgem3.py
python app/tool/download_reranker.py

# 4) 启动导入服务（8080）
python -m app.import_process.agent.api.import_server_v2

# 5) 启动查询服务（8001）
python -m app.query_process.api.query_server
```

启动后：

- 导入页 <http://127.0.0.1:8080/import>
- 问答页 <http://127.0.0.1:8001/chat.html>
- 健康检查 `curl http://127.0.0.1:8001/health`

> 必须在**项目根目录**执行，因为 `app` 是顶层包；也可以用
> `uvicorn --app-dir . app.query_process.api.query_server:app` 启动。

## 3. 环境变量

完整清单见仓库根目录 `.env.example`，关键项：

| 变量 | 说明 |
| --- | --- |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` | 百炼 OpenAI 兼容接口 |
| `LLM_DEFAULT_MODEL` / `VL_MODEL` | 对话模型 / 图片理解模型 |
| `BGE_M3_PATH` / `BGE_DEVICE` / `BGE_FP16` | 向量模型路径与推理参数 |
| `BGE_RERANKER_LARGE` | 重排模型路径 |
| `MILVUS_URL` / `CHUNKS_COLLECTION` / `ITEM_NAME_COLLECTION` | 向量库与集合 |
| `EMBEDDING_DIM` | 必须与向量模型维度一致（BGE-M3 为 1024） |
| `MONGO_URL` / `MONGO_DB_NAME` | 会话历史 |
| `MINIO_*` | 对象存储 |
| `MINERU_*` | PDF 解析 |
| `LOG_*` | 日志级别与保留 |

## 4. 生产部署建议

**反向代理（Nginx）**

```nginx
server {
    listen 80;
    server_name your-domain.com;

    location /import {
        proxy_pass http://127.0.0.1:8080;
    }

    location / {
        proxy_pass http://127.0.0.1:8001;
        proxy_buffering off;          # SSE 必须关闭缓冲
        proxy_read_timeout 3600s;
        proxy_set_header Connection "";
    }
}
```

**进程管理**

```bash
# systemd 示例（查询服务）
[Unit]
Description=zhanggui query service
After=network.target

[Service]
WorkingDirectory=/opt/RAG_Agent
ExecStart=/opt/RAG_Agent/.venv/bin/python -m app.query_process.api.query_server
Restart=always

[Install]
WantedBy=multi-user.target
```

**注意**

- 查询服务默认监听 `127.0.0.1:8001`，对外暴露需改 `0.0.0.0` 或交给反向代理。
- **不要开多个 uvicorn worker**：SSE 队列是进程内 `dict`，多进程会导致 `/stream` 与 `/query` 落在不同 worker 而收不到事件。需要水平扩展时，请把队列外置到 Redis。
- 导入任务是 `BackgroundTasks` 内的同步执行，单实例并发导入会争抢 CPU，建议限制并发或改为独立 worker 队列。
- 定期清理 `output/` 与 MinIO 中的中间产物。

## 5. 故障排查

| 现象 | 排查方向 |
| --- | --- |
| 启动报 Milvus 连接失败 | `MILVUS_URL` 是否正确（Docker 内为 `host.docker.internal`）、端口是否映射 |
| 首次导入极慢 | 首次加载 BGE-M3 / Reranker 权重属正常；确认 `BGE_FP16` 与设备配置 |
| 导入报 MinerU 相关错误 | `MINERU_MODEL_SOURCE` 是否可用；走云端需 `MINERU_API_TOKEN` |
| 检索不到刚导入的文档 | 导入 `status` 是否 `completed`；查询的商品名与入库的 `item_name` 是否一致 |
| 页面一直「API: 未连接」 | 查询服务是否启动、端口是否一致、浏览器是否跨域被拦 |
| SSE 收到 `ready` 后无进度 | 后端任务是否异常；查看服务端日志与任务 `status` |
| 图片不显示 | MinIO 是否可访问、`MINIO_ENDPOINT` 是否对客户端可达 |

## 6. 升级与回滚

```bash
git pull
uv sync                       # 按 uv.lock 对齐依赖
# 若 Milvus Schema 有变更，需要重建集合并重新导入文档
```

建议在升级前备份 MongoDB（会话历史）与 Milvus 数据目录。
