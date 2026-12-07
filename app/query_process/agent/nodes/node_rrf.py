import time
import sys

from app.core.logger import logger
from app.utils.task_utils import add_running_task, add_done_task


def rrf(embedding_list,top_k:int = 5):
    #先准备两个字典 一个存分数 另一个存chunk
    score_dict = {}
    chunk_dict = {}
    # source_with_weight = [
    #         (embedding_chunks,1.0),
    #         (hyde_embedding_chunks,1.0)
    #     ]
    #遍历该集合
    for chunk, weight in embedding_list:
        # source = 【{id: 实体的主键,distance:得分 0.8,entity:{chunk_id,content,title}} ,{} ,{}】
        # weight = 1.0
        # 嵌套遍历，遍历具体路的数据和chunk
        for rank, chunk in enumerate(chunk, start=1):
            #获取当前chunk_id
            chunk_id = chunk.get("id") or chunk.get("entity").get("chunk_id")
            #获取分数
            #根据当前chunk_id进行加权排序
            score_dict[chunk_id] =  score_dict.get(chunk_id, 0) + (1.0/(rank+60))*weight
            #获取chunk数据
            chunk_dict.setdefault(chunk_id, chunk) # 没有的时候才会添加

    merge = []
    #将chunk 和 分数 合并
    for chunk_id,score in score_dict.items():
        chunk = chunk_dict.get(chunk_id)
        merge.append((chunk,score))
        # [(chunk,score) , (chunk,score)]
    #将merge排序  （merge元素为 (chunk, score) 二元组，按下标1排序）
    merge.sort(key=lambda x: x[1], reverse=True)
    merged = merge[:top_k]
    rank_chunks  =  [chunk  for chunk,score in merged]
    logger.info(f"RRF结果：{rank_chunks}")
    logger.info(f"RRF加权融合排序完成")
    return rank_chunks

def node_rrf(state):
    """
    节点功能：Reciprocal Rank Fusion
    将多路召回的结果（向量、HyDE、Web、KG）进行加权融合排序。
    """
    print("---RRF---")
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    # 获取 embedding_chunks 和 hyde_search_embedding
    embedding_chunks = state.get("embedding_chunks", []) #原始问题进行向量检索
    hyde_embedding_chunks = state.get("hyde_embedding_chunks", []) #HyDE进行向量检索
    # 将 两个检索结果添加的一个集合中
    # (集合数据，权重weight)
    embedding_list =[(embedding_chunks,1.0),(hyde_embedding_chunks,1.0)]
    # 进行rrf 加权融合排序
    rank_chunk = rrf(embedding_list)
    # 将排序后的数据添加到state中
    state["rrf_chunks"] = rank_chunk
    add_done_task(state['session_id'], sys._getframe().f_code.co_name, state.get("is_stream"))
    return state


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print(">>> 启动 node_rrf 本地测试")
    print("=" * 50)

    mock_state = {
        "session_id": "test_rrf_session",
        "is_stream": False,
        "original_query": "HAK 180 烫金机怎么操作？",
        "rewritten_query": "HAK 180 烫金机的具体操作步骤是什么？",
        "item_names": ["HAK 180 烫金机"]
    }

    try:
        from app.query_process.agent.nodes.node_search_embedding import node_search_embedding
        from app.query_process.agent.nodes.node_search_embedding_hyde import node_search_embedding_hyde

        emb_res = node_search_embedding(mock_state)
        hyde_res = node_search_embedding_hyde(mock_state)
        mock_state['embedding_chunks'] = emb_res.get("embedding_chunks") or []
        mock_state['hyde_embedding_chunks'] = hyde_res.get("hyde_embedding_chunks") or []

        result = node_rrf(mock_state)
        rrf_chunks = result.get("rrf_chunks", [])

        emb_cnt = len(mock_state.get("embedding_chunks") or [])
        hyde_cnt = len(mock_state.get("hyde_embedding_chunks") or [])

        print("\n" + "=" * 50)
        print(">>> 测试结果摘要:")
        print(f"输入数量: Embedding={emb_cnt}, HyDE={hyde_cnt}")
        print(f"输出数量: {len(rrf_chunks)}")
        print("-" * 30)

        print("最终排名:")
        for i, doc in enumerate(rrf_chunks, 1):
            doc_id = doc.get("chunk_id") or doc.get("id")
            content = (doc.get("content") or "")[:20]
            print(f"Rank {i}: ID={doc_id}, Content={content}...")

        print("=" * 50)

    except Exception as e:
        logger.exception(f"测试运行期间发生未捕获异常: {e}")