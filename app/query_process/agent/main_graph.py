from langgraph.constants import START
from langgraph.graph import StateGraph, END

from app.query_process.agent.nodes.node_answer_output import node_answer_output
from app.query_process.agent.nodes.node_search_embedding import node_search_embedding
from app.query_process.agent.nodes.node_item_name_confirm import node_item_name_confirm
from app.query_process.agent.nodes.node_query_kg import node_query_kg
from app.query_process.agent.nodes.node_rerank import node_rerank
from app.query_process.agent.nodes.node_rrf import node_rrf
from app.query_process.agent.nodes.node_search_embedding_hyde import node_search_embedding_hyde
from app.query_process.agent.nodes.node_web_search_mcp import node_web_search_mcp
from app.query_process.agent.state import QueryGraphState, create_query_default_state

# 导入所有节点函数


builder = StateGraph(QueryGraphState)

builder.add_node("node_item_name_confirm",node_item_name_confirm)
builder.add_node("node_answer_output",node_answer_output)
builder.add_node("node_rerank",node_rerank)
builder.add_node("node_rrf",node_rrf)
builder.add_node("node_search_embedding",node_search_embedding)
builder.add_node("node_search_embedding_hyde",node_search_embedding_hyde)
builder.add_node("node_web_search_mcp",node_web_search_mcp)

builder.add_edge(START, "node_item_name_confirm")
def node_route(state:QueryGraphState):
    if state.get("answer"):
        return "node_answer_output"
    return ["node_search_embedding", "node_search_embedding_hyde", "node_web_search_mcp"]
builder.add_conditional_edges("node_item_name_confirm", node_route,{
             "node_answer_output":"node_answer_output",
             "node_search_embedding":"node_search_embedding",
             "node_search_embedding_hyde":"node_search_embedding_hyde",
             "node_web_search_mcp":"node_web_search_mcp"

})
builder.add_edge("node_search_embedding", "node_rrf")
builder.add_edge("node_search_embedding_hyde", "node_rrf")
builder.add_edge("node_web_search_mcp", "node_rrf")
builder.add_edge("node_rrf", "node_rerank")
builder.add_edge("node_rerank", "node_answer_output")
builder.add_edge("node_answer_output", END)

query_app = builder.compile()


# ============================================================
# 全节点测试入口：python app/query_process/agent/main_graph.py
# ============================================================
# 测试数据说明：
#   基于 doc 目录下已导入知识库的《万用表RS-12的使用.pdf》
#   （Milvus: kb_chunks 含其切片、kb_item_names 含"数字万用表RS-12"），
#   可覆盖全链路：商品名确认 -> 三路检索(向量/HyDE/Web) -> RRF -> Rerank -> 答案生成。
if __name__ == "__main__":
    import json

    from app.core.logger import logger

    # ===================== 测试数据 =====================
    test_state = create_query_default_state(
        session_id="test_main_graph_full_flow",
        original_query="数字万用表RS-12怎么测量电阻？",
        is_stream=False,
    )

    logger.info("===== 开始运行 query_app 全节点测试 =====")
    final_state = None
    # 流式执行整张图：event 为 {节点名: 该节点返回的state更新}
    for event in query_app.stream(test_state):
        for node_name, node_state in event.items():
            logger.info(f"节点[{node_name}]执行完成")
            final_state = node_state

    logger.info("===== 全节点测试结束 =====")
    print("\n===== 最终状态 =====")
    print(json.dumps(final_state, ensure_ascii=False, indent=2, default=str)[:3000])
    print("\n===== 结果摘要 =====")
    print("item_names      :", final_state.get("item_names") if final_state else None)
    print("embedding_chunks:", len(final_state.get("embedding_chunks", [])) if final_state else 0)
    print("hyde 检索数量    :", len(final_state.get("hyde_embedding_chunks", [])) if final_state else 0)
    print("web_search_docs :", len(final_state.get("web_search_docs", [])) if final_state else 0)
    print("rrf_chunks      :", len(final_state.get("rrf_chunks", [])) if final_state else 0)
    print("reranked_docs   :", len(final_state.get("reranked_docs", [])) if final_state else 0)
    print("answer 预览      :", str(final_state.get("answer", ""))[:200] if final_state else "")


