"""
导入服务 (import_server_v2)
================================
按 import_server 的功能重写的新版本，保存为新文件，不覆盖原文件。

与原始 import_server.py 的差异（改进点）：
1. 修正 /import 页面路径：实际页面位于 app/import_process/agent/page/import.html
   （原代码少了一层 agent 目录，导致一直 404「导入页面不存在！！」）。
2. 上传接口增加文件类型校验（仅允许 .pdf / .md）、文件名安全清理、
   空文件/空请求防护，返回更明确的错误信息。
3. 后台图执行异常时，将错误原因写入任务结果（set_task_result），
   前端可通过 /status/{task_id} 拿到失败原因，而不是只看到 failed。
4. 复用 task_utils 的状态常量（TASK_STATUS_*），避免魔法字符串。
5. 监听地址/端口支持环境变量覆盖（默认 127.0.0.1:8080，与前端页面一致）。
6. 全文件类型注解 + 模块级 docstring，保持与项目其他节点一致的注释风格。

接口列表（与 import_server 保持一致，前端页面无需改动）：
- GET  /import              -> 返回导入页面 import.html
- POST /upload              -> 接收 PDF/MD 文件，落盘并异步启动知识库导入图
- GET  /status/{task_id}    -> 查询任务状态/已完成节点/运行中节点/失败原因
"""

import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

import uvicorn
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

# 项目内部工具/配置/客户端
from app.utils.path_util import PROJECT_ROOT
from app.utils.task_utils import (
    add_running_task,
    add_done_task,
    get_done_task_list,
    get_running_task_list,
    update_task_status,
    get_task_status,
    set_task_result,
    get_task_result,
    TASK_STATUS_PROCESSING,
    TASK_STATUS_COMPLETED,
    TASK_STATUS_FAILED,
)
from app.import_process.agent.state import get_default_state
from app.import_process.agent.main_graph import kb_import_app  # LangGraph全流程编译实例
from app.core.logger import logger  # 项目统一日志工具

# ===================== 常量配置 =====================
# 上传文件类型白名单（按小写后缀校验）
ALLOWED_EXTENSIONS: List[str] = [".pdf", ".md"]
# 导入页面路径（注意：页面在 agent/page 目录下，不是 import_process/page）
IMPORT_HTML_PATH: Path = PROJECT_ROOT / "app" / "import_process" / "agent" / "page" / "import.html"
# 服务监听配置（支持环境变量覆盖，默认与 import.html 中 API_BASE 一致）
SERVER_HOST: str = os.getenv("IMPORT_SERVER_HOST", "127.0.0.1")
SERVER_PORT: int = int(os.getenv("IMPORT_SERVER_PORT", "8080"))

# ===================== FastAPI 应用实例 =====================
# 标题和描述会在 Swagger 文档(http://ip:port/docs)中展示
app = FastAPI(
    title="File Import Service",
    description="Web service for uploading files to Knowledge Base (PDF/MD → 解析 → 切分 → 向量化 → Milvus入库)"
)

# 跨域中间件配置：解决前端调用后端接口的跨域限制
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有前端域名访问（生产环境建议指定具体域名）
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ===================== 页面路由 =====================
@app.get("/import", response_class=FileResponse)
async def get_import_page() -> FileResponse:
    """
    导入页面：返回静态 HTML 文件。
    页面文件缺失时返回 404 并给出明确提示，便于排查路径问题。
    """
    if not IMPORT_HTML_PATH.exists():
        logger.error(f"导入页面不存在：{IMPORT_HTML_PATH}")
        raise HTTPException(status_code=404, detail=f"导入页面不存在！！{IMPORT_HTML_PATH}")
    return FileResponse(path=IMPORT_HTML_PATH, media_type="text/html")


# ===================== 后台图执行 =====================
def run_import_graph(task_id: str, local_file_path: str, local_dir: str) -> None:
    """
    异步执行知识库导入图（在 BackgroundTasks 中运行）。

    :param task_id: 任务唯一ID
    :param local_file_path: 落盘后的原始文件路径
    :param local_dir: 本次任务的输出目录
    """
    # 记录任务初始阶段（上传动作由 /upload 接口负责 add_running/add_done，
    # 这里只需把 upload_file 标记为已完成，避免重复 add_running 导致其一直挂在running列表）
    add_done_task(task_id, "upload_file")
    try:
        # 更新任务全局状态为 processing
        update_task_status(task_id, TASK_STATUS_PROCESSING)
        # 构造图初始状态：默认状态 + 本次任务参数
        init_state = get_default_state()
        init_state["task_id"] = task_id
        init_state["local_file_path"] = local_file_path
        init_state["local_dir"] = local_dir
        # 流式执行图：event 为 {节点名: 节点返回的state}
        for event in kb_import_app.stream(init_state):
            for node_name, result in event.items():
                logger.info(f"节点：{node_name}已经完成执行，执行结果为：{result}")
        # 全部节点执行完成
        update_task_status(task_id, TASK_STATUS_COMPLETED)
        set_task_result(task_id, "message", "导入完成")
        logger.info(f"{task_id}:图状态执行完毕！！")
    except Exception as e:
        # 记录失败原因到任务结果，前端可读；同时回写状态
        logger.exception("====图执行失败！发生异常====")
        set_task_result(task_id, "error", str(e))
        update_task_status(task_id, TASK_STATUS_FAILED)


# ===================== 文件上传 + 启动导入 =====================
@app.post("/upload")
async def upload_file(background_tasks: BackgroundTasks,
                      files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    """
    接收上传文件（PDF/MD），落盘到 output/日期/task_id/ 目录，
    并为每个文件异步启动一条知识库导入任务。

    :param background_tasks: FastAPI 后台任务
    :param files: 上传的文件列表（multipart/form-data，字段名 files）
    :return: 包含 task_ids 的 JSON 响应
    """
    # 1. 校验请求中确实包含文件
    if not files:
        raise HTTPException(status_code=400, detail="未接收到任何文件，请选择 PDF/MD 文件后重试")

    # 2. 整理输出目录：output / 日期文件夹
    today_str = datetime.now().strftime("%Y%m%d")
    base_out_path: Path = PROJECT_ROOT / "output" / today_str
    base_out_path.mkdir(parents=True, exist_ok=True)

    task_ids: List[str] = []
    rejected: List[str] = []  # 记录被拒绝的文件（类型不支持/内容为空）

    # 3. 循环处理每个上传文件
    for file in files:
        # 3.1 文件名安全清理：仅保留 basename，防止路径穿越
        raw_name: str = file.filename or ""
        safe_name: str = Path(raw_name).name
        # 3.2 校验扩展名（白名单）
        ext: str = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            rejected.append(f"{raw_name}(仅支持PDF/MD)")
            logger.warning(f"文件类型不支持，已跳过：{raw_name}")
            continue

        task_id: str = str(uuid.uuid4())  # uuid不重复
        task_ids.append(task_id)
        add_running_task(task_id, "upload_file")
        # 3.3 落盘：output/日期/task_id/文件名
        dir_path: Path = base_out_path / task_id
        dir_path.mkdir(parents=True, exist_ok=True)
        local_file_path: Path = dir_path / safe_name
        try:
            with local_file_path.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            if local_file_path.stat().st_size == 0:
                # 空文件：拒绝并清理
                local_file_path.unlink(missing_ok=True)
                rejected.append(f"{raw_name}(文件内容为空)")
                task_ids.remove(task_id)
                continue
        except Exception as e:
            logger.error(f"{task_id}:文件保存失败：{e}")
            rejected.append(f"{raw_name}(保存失败)")
            task_ids.remove(task_id)
            continue

        # 3.4 异步执行知识库导入图
        background_tasks.add_task(run_import_graph, task_id, str(local_file_path), str(dir_path))
        logger.info(f"{task_id}:完成文件上传，并开启了对应的异步任务！！")
        add_done_task(task_id, "upload_file")

    # 4. 返回结果
    message: str = f"完成了文件上传，并开启了异步任务！文件数量为: {len(task_ids)}"
    if rejected:
        message += f"；被拒绝的文件: {rejected}"
    return {
        "code": 200,
        "message": message,
        "task_ids": task_ids,
        "rejected": rejected,
    }


# ===================== 任务状态查询 =====================
@app.get("/status/{task_id}", summary="任务状态查询", description="根据TaskID查询单个文件的处理进度和全局状态")
async def get_task_progress(task_id: str) -> Dict[str, Any]:
    """
    任务状态查询接口（前端轮询，如每2秒一次）。

    :param task_id: 全局唯一任务ID（由/upload接口返回）
    :return: 任务全局状态、已完成节点、运行中节点、失败原因
    """
    task_status_info: Dict[str, Any] = {
        "code": 200,
        "task_id": task_id,
        "status": get_task_status(task_id),                 # pending/processing/completed/failed
        "done_list": get_done_task_list(task_id),           # 已完成的节点/阶段列表（中文）
        "running_list": get_running_task_list(task_id),     # 正在运行的节点/阶段列表（中文）
        "error": get_task_result(task_id, "error"),         # 失败原因（failed 时有值）
    }
    logger.info(
        f"[{task_id}] 任务状态查询，当前状态：{task_status_info['status']}，"
        f"已完成节点：{task_status_info['done_list']}")
    return task_status_info


# ===================== 启动入口 =====================
if __name__ == "__main__":
    logger.info(f"启动导入服务：http://{SERVER_HOST}:{SERVER_PORT}/import")
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT)
