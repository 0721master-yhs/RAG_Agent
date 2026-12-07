import asyncio
import json
import time
import sys
from app.core.logger import logger
from agents.mcp import MCPServerStreamableHttp

from app.conf.bailian_mcp_config import mcp_config
from app.utils.task_utils import add_done_task,add_running_task
MCP_API_TOKEN = mcp_config.api_key
MCP_BASE_URL = mcp_config.mcp_base_url
async def search_mcp(query):
    #  1. 创建MCPServerStreamableHttp对象
    mcp_client = MCPServerStreamableHttp(
        name="search_mcp",
        params={
            # 核心参数
            "url": MCP_BASE_URL,
            "headers": {"Authorization": f"Bearer {MCP_API_TOKEN}"},
            "timeout": 10,  # 连接超时时间
        },
        max_retry_attempts=3)
    try:
        #     连接mcp客户端
        await mcp_client.connect()
        tools = await mcp_client.list_tools()
        result = await mcp_client.call_tool(tool_name="bailian_web_search", arguments={
            "query": query,
            "count": 5,        })
        return result
    finally:
        await mcp_client.cleanup()

def node_web_search_mcp(state):
    """
    节点功能，调用外部搜索引擎补充信息
    :param state:
    :return:
    """
    add_running_task(state["session_id"], sys._getframe().f_code.co_name,state["is_stream"])
    print("---node-web-search-mcp处理---")
    query = state["rewritten_query"]
    #   调用网络搜索方法获取结果
    result = asyncio.run(search_mcp(query))
    # 3.
    # 结果处理即可
    # {
    #   "isError": false,
    #   "content": [
    #     {
    #       "text": "{\"pages\":[{\"snippet\":\"和讯首页|手机和讯 登录注册 股票客户端 Android 股票客户端 iPhone\",\"hostname\":\"和讯网\",\"hostlogo\":\"https://img.alicdn.com/imgextra/i3/O1CN01VcUfI91cc0kCH3Gt2_!!6000000003620-73-tps-32-32.ico\",
    #                               \"title\":\"行情中心-和讯网 国内全面的即时行情数据服务中心\",
    #                               \"url\":\"https://quote.hexun.com/\"},
    #                            {\"snippet\":\"数据中心\",\"hostname\":\"东方财富网\",\"hostlogo\":\"https://img.alicdn.com/imgextra/i1/O1CN01iL4mYC1cF6vgiem0A_!!6000000003570-55-tps-32-32.svg\",\"title\":\"股票\",\"url\":\"https://stock.eastmoney.com/\"},{\"snippet\":\"意见反馈\",\"hostname\":\"东方财富网\",\"hostlogo\":\"https://quote.eastmoney.com/favicon.ico\",\"title\":\"行情中心:国内快捷全面的股票、基金、期货、美股、港股、外汇、黄金、债券行情系统_东方财富网\",\"url\":\"https://quote.eastmoney.com/center/qqzs.html#!/stealingyourhistory\"}],\"request_id\":\"faa40120-ee17-4401-a6c5-9970da077c05\",\"tools\":[],\"status\":0}",
    #       "type": "text"
    #     }
    #   ]
    # }
    # web_documents = []
    # MCP返回内容不稳定（可能为空/错误信息），解析失败时降级为空列表，不阻塞整个查询链路
    try:
        content_list = result.content if result else []
        raw_text = content_list[0].text if content_list and hasattr(content_list[0], "text") else ""
        web_documents = json.loads(raw_text).get("pages", []) if raw_text.strip() else []
    except (json.JSONDecodeError, KeyError, IndexError, TypeError, AttributeError) as e:
        logger.warning(f"MCP搜索结果解析失败，使用空结果兜底：{e}")
        web_documents = []
    logger.info(f"mcp搜索的结果为:{web_documents}")

    add_done_task(state["session_id"],sys._getframe().f_code.co_name,state["is_stream"])
    # 调用mcp外部引擎

    return {"web_search_docs":web_documents}