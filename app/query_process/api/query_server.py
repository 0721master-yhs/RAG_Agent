from pathlib import Path
import uuid
import uvicorn
from fastapi import FastAPI, BackgroundTasks, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.cors import CORSMiddleware
from transformers.utils.hub import SESSION_ID

from app.core.logger import logger
from app.query_process.agent.state import create_query_default_state
from app.utils.task_utils import *
from app.utils.sse_utils import create_sse_queue, SSEEvent, sse_generator
from app.clients.mongo_history_utils import *
from app.query_process.agent.main_graph import query_app

# 后续导入启动图对象
#from app.query_process.main_graph import query_app


# 定义fastapi对象
app = FastAPI(title="query service",description="掌柜智库查询服务！")
# 跨域问题解决
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

#查询健康状态
@app.get('/health')
async def health():
    logger.info("触发后台检查接口，数据一切正常")
    return {"status":"ok"}


#返回html页面
@app.get('/chat.html')
async def chat_get():
    from app.utils.path_util import PROJECT_ROOT
    chat_root_path = PROJECT_ROOT / "app" / "query_process" / "page" / "chat.html"
    if not chat_root_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(chat_root_path)


class QueryRequest(BaseModel):
    query:str = Field(description="查询内容") #必须填写
    session_id:str = Field(description="会话id")
    is_stream:bool = Field(description="是否流式返回")


def run_query_graph(session_id:str, query:str, is_stream:bool):
    #任务开启
    update_task_status(session_id, "processing", is_stream)
    state = create_query_default_state(
        session_id=session_id,
        original_query=query,
        is_stream=is_stream
    )
    try:
        query_app.invoke(state)
        update_task_status(session_id, "completed", is_stream)
    except Exception as e:
        logger.error(f"查询出错：{str(e)}", exc_info=True)
        # 将错误写入任务结果，前端 /status 可读（非流式下 SSE push 无连接会失败，需单独记录）
        set_task_result(session_id, "error", str(e))
        update_task_status(session_id, "failed", is_stream)
        try:
            push_to_session(session_id, SSEEvent.ERROR, {"error": str(e)})
        except Exception:
            pass






@app.post('/query')
async def query(request:QueryRequest, background_tasks: BackgroundTasks):
    user_query = request.query
    session_id = request.session_id or str(uuid.uuid4())
    is_stream = request.is_stream

    if is_stream:
#         异步执行
#         创建一个队列
        create_sse_queue(session_id)
        # 后台执行查询图（run_query_graph 内部构造 state 后 invoke，节点通过 SSE 推送进度/增量/最终结果）
        background_tasks.add_task(run_query_graph, session_id, user_query, is_stream)
        logger.info(f"query:{user_query}已经开启了异步和流式处理！！")
        return {
            "session_id": session_id,
            "message": "本次查询处理中...."
        }

    else:
#          同步执行
        run_query_graph(session_id, user_query, is_stream)
        answer = get_task_result(session_id,"answer")  # task_utils 封装的一个存储会话结果函数
        # 返回对应的json数据即可
        logger.info(f"query:{user_query}开启同步处理！处理结果为：{answer}!")
        return {
            "answer": answer,
            "session_id": session_id,
            "message": "本次查询处理完毕！",
            "done_list": []
        }


# 任务状态查询接口（前端进度轮询兼容）
@app.get('/status/{task_id}')
async def task_status(task_id: str):
    return {
        "code": 200,
        "task_id": task_id,
        "status": get_task_status(task_id),
        "done_list": get_done_task_list(task_id),
        "running_list": get_running_task_list(task_id),
        "answer": get_task_result(task_id, "answer"),
        "error": get_task_result(task_id, "error"),
        "image_urls": [],
    }

@app.get('/stream/{session_id}')
async def stream(session_id: str, request: Request):
    """
        :param session_id:
        :param request: 前端的原生请求对象，可以判断是否断开连接！！
        :return:
        """
    logger.info(f"session_id = {session_id}客户端，已经和后台建立了长连接！")
    return StreamingResponse(
        sse_generator(session_id, request),
        media_type="text/event-stream"
    )

@app.get('/history/{session_id}')
async def get_recent_history(session_id: str):
    chat_history = get_recent_history(session_id)
    return {"session_id": session_id, "items": chat_history}


@app.delete('/history/{session_id}')
async def delete_history_session(session_id:str):
    deleted_count = clear_history(session_id)
    return {"message":"history cleared",
            "deleted_count":deleted_count}
if __name__ == '__main__':
    uvicorn.run(app, host="127.0.0.1", port=8001)
