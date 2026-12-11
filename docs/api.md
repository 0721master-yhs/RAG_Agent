---
title: HTTP API 参考
---

# HTTP API 参考

两个服务均为 FastAPI 应用，启动后自带 Swagger 文档：

| 服务 | 默认地址 | 文档 |
| --- | --- | --- |
| 导入服务 | `http://127.0.0.1:8080` | `/docs` |
| 查询服务 | `http://127.0.0.1:8001` | `/docs` |

所有接口返回 JSON（页面路由返回 HTML，流式接口返回 `text/event-stream`）。

## 1. 导入服务

### `GET /import`

返回导入页面 `import.html`。

### `POST /upload`

上传一个或多个 PDF / Markdown 文件，落盘到 `output/{yyyyMMdd}/{task_id}/` 并异步启动导入图。

| 参数 | 位置 | 说明 |
| --- | --- | --- |
| `files` | multipart/form-data | 文件列表，仅接受 `.pdf` / `.md`，单文件不能为空 |

响应：

```json
{
  "code": 200,
  "message": "完成了文件上传，并开启了异步任务！文件数量为: 1",
  "task_ids": ["0f3c2f4e-..."],
  "rejected": []
}
```

被拒绝的文件（类型不符 / 空文件 / 保存失败）会出现在 `rejected` 中，其余文件照常处理。

### `GET /status/{task_id}`

查询导入任务进度，前端建议 1–2 秒轮询一次。

```json
{
  "code": 200,
  "task_id": "0f3c2f4e-...",
  "status": "processing",
  "done_list": ["upload_file", "node_pdf_to_md"],
  "running_list": ["node_md_img"],
  "error": null
}
```

| 字段 | 说明 |
| --- | --- |
| `status` | `pending` / `processing` / `completed` / `failed` |
| `done_list` | 已完成的节点函数名 |
| `running_list` | 正在运行的节点 |
| `error` | 失败原因（`failed` 时有值） |

## 2. 查询服务

### `GET /health`

```json
{ "status": "ok" }
```

### `GET /chat.html`

返回问答页面。

### `POST /query`

发起问答。

```json
{
  "query": "数字万用表 RS-12 怎么测量电阻？",
  "session_id": "可选的会话 ID",
  "is_stream": true
}
```

`session_id` 为空时服务端自动生成；`is_stream=true` 时立即返回 `session_id`，答案通过 SSE 推送。

**流式响应：**

```json
{ "session_id": "abc", "message": "本次查询处理中...." }
```

**同步响应**（`is_stream=false`）：

```json
{
  "answer": "完整答案",
  "session_id": "abc",
  "message": "本次查询处理完毕！",
  "done_list": []
}
```

### `GET /stream/{session_id}`

建立 SSE 长连接，`Content-Type: text/event-stream`。

```text
event: ready
data: {}

event: progress
data: {"done_list":["node_item_name_confirm"],"running_list":["node_search_embedding"],"status":"processing"}

event: delta
data: {"delta":"根据"}

event: final
data: {"answer":"完整答案","image_urls":["http://minio/..."]}

event: __close__
data: {}
```

| 事件 | 载荷 | 说明 |
| --- | --- | --- |
| `ready` | `{}` | 连接建立 |
| `progress` | `done_list`、`running_list`、`status` | 节点进度 |
| `delta` | `delta` | LLM 增量文本 |
| `final` | `answer`、`image_urls` | 最终答案与图片 |
| `error` | `error` | 执行异常 |
| `__close__` | — | 服务端主动关闭 |

### `GET /status/{task_id}`

与导入服务同名接口兼容，额外返回 `answer`、`error`、`image_urls`，便于非流式前端轮询。

### `GET /history/{session_id}`

返回最近若干轮会话记录（由 `history` 配置决定条数）。

```json
{ "session_id": "abc", "items": [ { "role": "user", "text": "...", "item_names": [] } ] }
```

### `DELETE /history/{session_id}`

清空指定会话历史。

```json
{ "message": "history cleared", "deleted_count": 6 }
```

## 3. 调用示例

**上传并轮询**

```bash
TASK=$(curl -s -F "files=@doc/万用表RS-12的使用.pdf" http://127.0.0.1:8080/upload | jq -r '.task_ids[0]')
curl -s http://127.0.0.1:8080/status/$TASK
```

**流式问答**

```bash
curl -N -X POST http://127.0.0.1:8001/query \
  -H "Content-Type: application/json" \
  -d '{"query":"RS-12 怎么测电阻？","session_id":"demo","is_stream":true}'

curl -N http://127.0.0.1:8001/stream/demo
```

**同步问答**

```bash
curl -s -X POST http://127.0.0.1:8001/query \
  -H "Content-Type: application/json" \
  -d '{"query":"RS-12 怎么测电阻？","session_id":"demo","is_stream":false}'
```

## 4. 错误处理

| 场景 | 表现 |
| --- | --- |
| 上传非法类型 / 空文件 | `200`，文件被跳过并写入 `rejected` |
| 页面文件缺失 | `404`，`detail` 含具体路径 |
| 查询执行异常 | 流式：`event: error`；非流式：任务结果中 `error` 有值 |
| SSE 客户端断开 | 服务端检测到断开后退出生成器并清理队列，不报错 |

> 生产环境请为两个服务配置反向代理与超时策略；SSE 需要关闭代理缓冲（Nginx：`proxy_buffering off;`）。
