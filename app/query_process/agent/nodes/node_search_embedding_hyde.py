import time
import sys

from langchain_core.messages import HumanMessage

from app.clients.milvus_utils import get_milvus_client, create_hybrid_search_requests, hybrid_search
from app.conf.milvus_config import milvus_config
from app.core.logger import logger
from app.core.load_prompt import load_prompt
from app.lm.embedding_utils import generate_embeddings
from app.lm.lm_utils import get_llm_client
from app.utils.task_utils import  add_done_task,add_running_task

def node_search_embedding_hyde(state):
    """
    节点功能：HyDE (Hypothetical Document Embedding)
    先让 LLM 生成假设性答案，再对答案进行向量检索，提高召回率。
    """
    print("---HyDE 开始处理---")
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    # 调用llm搜索假设性答案
    # 获取提示词
    query = state["rewritten_query"]
    prompt = load_prompt("hyde_prompt",rewritten_query=query)
    llm = get_llm_client()
    # 搜索假设性答案
    message = [HumanMessage(content=prompt)]
    response = llm.invoke(message)
    # 获取假设性答案
    hyde_doc = response.content
    logger.info(f"使用模型生成假设性答案，问题：{query},答案：{hyde_doc}")
    # 获取向量数据库
    milvus_client = get_milvus_client()
    #  将假设性答案将进行向量化
    hyde_doc_embedding = generate_embeddings([hyde_doc])
    # 获取稀疏向量和稠密向量
    item_names = state["item_names"]
    item_name_str = ', '.join(f'"{item}"' for item in item_names)
    sparse_vector = hyde_doc_embedding['sparse'][0]
    dense_vector = hyde_doc_embedding['dense'][0]
    # 创建混合向量检索
    reqs= create_hybrid_search_requests(sparse_vector=sparse_vector,
                                        dense_vector=dense_vector,
                                        expr=f"item_name in [{item_name_str}]")
    # 进行向量混合检索
    resp = hybrid_search(
        client=milvus_client,
        collection_name=milvus_config.chunks_collection,
        reqs=reqs,
        ranker_weights=(0.9, 0.1),
        output_fields=["item_name", "content", "title", "parent_title", "chunk_id"]
    )
    # 5.处理返回结果
    # 注意：返回key必须与 QueryGraphState schema 字段一致（hyde_embedding_chunks），
    #       否则 LangGraph 会丢弃未声明字段，下游 node_rrf 拿不到HyDE结果
    hyde_embedding_chunks = resp[0] if resp else []
    logger.info(f"假设性问题检索结果：{hyde_embedding_chunks}")
    # ...
    add_done_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    print("---HyDE 处理结束---")
    return {"hyde_embedding_chunks": hyde_embedding_chunks}
