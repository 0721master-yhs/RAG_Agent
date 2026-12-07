from app.clients.milvus_utils import create_hybrid_search_requests, get_milvus_client, hybrid_search
from app.conf.milvus_config import milvus_config
from app.lm.embedding_utils import generate_embeddings
from app.query_process.agent.state import QueryGraphState
import sys

from app.utils.task_utils import add_running_task, add_done_task


def node_search_embedding(state: QueryGraphState) -> QueryGraphState:
    """
    节点: 向量检索 (node_search_embedding)
    为什么叫这个名字: 使用 BGE-M3 对原始问题进行向量检索。
    未来要实现:
    1. 将问题向量化。
    2. 在 Milvus 中检索相似切片。
    3. 将结果保存到 state["embedding_chunks"]。
    """
    print("---量内容检索 开始处理---")
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    # 将用户问题向量化 通过向量数据库中的 chunk进行 查询
    # 获取用户问题
    query = state["rewritten_query"]
    # 再获取item_names
    item_names = state["item_names"]
    # 空item_names守卫：避免构造 "item_name in []" 空表达式，直接返回空结果
    if not item_names:
        print("item_names为空，跳过向量检索")
        add_done_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
        return {"embedding_chunks": []}
    # 获取数据库客户端
    milvus_client = get_milvus_client()
    # 调用嵌入模型接口
    embedding_query = generate_embeddings([query])
    dense_vector = embedding_query['dense'][0]
    sparse_vector = embedding_query['sparse'][0]
    item_names_str = ','.join(f'"{item}"' for item in item_names)
    # 构建混合检索请求
    reqs = create_hybrid_search_requests(dense_vector=dense_vector,
                                         sparse_vector=sparse_vector,
                                         expr=f"item_name in [{item_names_str}]")
    # 发送检索请求
    res = hybrid_search(client=milvus_client,
                  reqs=reqs,
                  ranker_weights=(0.9, 0.1),
                  output_fields=["chunk_id", "content","file_title", "title", "parent_title", "item_name"],#输出字段
                  limit=5,
                  norm_score=True,
                  collection_name=milvus_config.chunks_collection  # 检索切片集合（含content正文），而非item_name集合
                  )
    embedding_chunks = res[0] if res else []
    print(f"检索结果: {embedding_chunks}")
    add_done_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    return {"embedding_chunks": embedding_chunks}
