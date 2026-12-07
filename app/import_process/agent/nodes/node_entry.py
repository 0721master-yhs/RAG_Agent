import os.path
import sys

from app.core.logger import logger
from app.import_process.agent.state import ImportGraphState
from app.utils.task_utils import add_done_task, add_running_task


def node_entry(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 入口节点 (node_entry)
    为什么叫这个名字: 作为图的 Entry Point，负责接收外部输入并决定流程走向。
    未来要实现:
    1. 接收文件路径。
    2. 判断文件类型 (PDF/MD)。
    3. 设置 state 中的路由标记 (is_pdf_read_enabled / is_md_read_enabled)。
    """
    function_name = sys._getframe().f_code.co_name
    add_running_task(state["task_id"], function_name)

    logger.info(f">>> 开始执行任务节点[{function_name}],state状态为:{state}")
    # 进行非空判断
    local_file_path = state.get("local_file_path")
    if local_file_path is None:
        logger.error(f"节点[{function_name}]: 传入文件为空，无法继续解析")
        return state
    # 解析文件类型
    if local_file_path.endswith(".pdf"):
        state["is_pdf_read_enabled"] = True
        state["pdf_path"] = local_file_path

    elif local_file_path.endswith(".md"):
        state["is_md_read_enabled"] = True
        state["md_path"] = local_file_path
    else:
        logger.error(f"节点[{function_name}]: 输入文件类型不支持，请传入PDF或MD文件")

    logger.info(f">>> 结束执行任务节点[{function_name}],state状态为:{state}")
    file_title = os.path.basename(local_file_path).split(".")[0]
    state["file_title"] = file_title
    # 结束：记录节点运行状态
    add_done_task(state["task_id"], function_name)
    return state