import time
import sys

from app.lm.reranker_utils import get_reranker_model
from app.utils.task_utils import add_running_task, add_done_task
from app.core.logger import logger
# 全局变量 不从state 读取
# -----------------------------
# 动态 TopK 硬上限：最多取前 N 条（<=10）
RERANK_MAX_TOPK: int = 10
# 最小 TopK：至少保留前 N 条（>=1，且 <= RERANK_MAX_TOPK）
RERANK_MIN_TOPK: int = 1
# 断崖阈值（相对）
RERANK_GAP_RATIO: float = 0.25
# 断崖阈值（绝对）
RERANK_GAP_ABS: float = 0.5 # 最大间断分值


def merge_rrf_mcp(state):
    #获取 rrf 和 mcp 的集合
    web_search_docs = state.get("web_search_docs", [])
    rrf_chunks = state.get("rrf_chunks", [])
   # [
   #       rrf = {id:chunk_id,distance:0.x,entity:{chunk_id,content,title}}
   #       mcp = {snippet: 内容,title:标题,url:关联的文章或者图片的地址}
   #       {
   #          text:内容 snippet content,
   #          chunk_id: chunk_id rrf有  mcp None,
   #          title: title ,
   #          url : rrfNone mcp url ,
   #          source: web -> mcp  || local -> rrf
   #       }
   #    ]
    doc_list = []
    # rrf
    for rrf in rrf_chunks:
        text = rrf.get("entity", {}).get("content", "")
        chunk_id = rrf.get("entity", {}).get("chunk_id", "")
        title = rrf.get("entity", {}).get("title", "")
        doc_list.append({"text": text,
                         "chunk_id": chunk_id,
                         "title": title,
                         "url": "",
                         "source": "local"})
    for mcp in web_search_docs:
        text = mcp.get("snippet", "")
        title = mcp.get("title", "")
        url = mcp.get("url", "")
        doc_list.append({"text": text,
                         "chunk_id": None,
                         "title": title,
                         "url": url,
                         "source": "web"})
    logger.info(f"多路数据融合完毕，结果为: {doc_list}")
    return doc_list


def rerank(doc_list,state):
    # 空输入守卫：FlagReranker.compute_score([]) 内部访问 sentence_pairs[0] 会抛
    # IndexError（list index out of range），检索结果为空时必须跳过打分
    if not doc_list:
        logger.info("没有可重排的文档（检索结果为空），直接返回空列表")
        return []
#     对多路结果进行精排
#       加载排序模型
    rerank = get_reranker_model()
#     获取原有问题
    rewritten_query = state.get("rewritten_query", "")
    # 获取答案
    text = [ doc["text"] for doc in doc_list]
#     将原问题和答案组合
    questions_pairs = [[rewritten_query, text] for text in text]
# 装到列表中，调用打分方法
# 返回值： [0.93,0.91,0.90,0.39,0.6,0.5,0.4,0.3,0.2,0.1] 成对问题对应的分！ 顺序也是相同
    rerank_scores = rerank.compute_score(questions_pairs,normalize=True)
#    将原有数据增加分数
    doc_list_with_score = []
    for score,item in zip( rerank_scores,doc_list):
        item["score"] = score
        doc_list_with_score.append(item)
    doc_list_with_score.sort(key=lambda x: x["score"], reverse=True)
    # 排序 成功
    logger.info(f"已经完成排序和打分！最终结果为：{doc_list_with_score}")
    return doc_list_with_score


def topk_and_gap(rerank_docs):
    max_topk = RERANK_MAX_TOPK  # 至多获取的元素的数量
    min_topk = RERANK_MIN_TOPK  # 至少获取的元素数量
    gap_abs = RERANK_GAP_ABS  # 断崖的分差    0.9  0.64 =》 0.26 （分）
    gap_ratio = RERANK_GAP_RATIO  # 断崖的百分比  （1-2）/ 1  =》 0.25 保留
    #判断max与集合长度的大小
    topk = min(max_topk, len(rerank_docs))
    if topk > min_topk:
        for index  in range(min_topk-1,topk-1):
#             获取 前后的分数
            score1 = rerank_docs[index]["score"]
            score2 = rerank_docs[index+1]["score"]
            gap = score1 - score2
            gap_ratio = gap / (abs(score1)+1e-6)
            if gap > gap_abs or gap_ratio > RERANK_GAP_RATIO:
                logger.info(f"数据集合{index}和{index + 1}的位置发生了断崖，结束循环！！")
                topk = index+1
                break
    logger.info(f"最终截取的长度：{topk},截取的内容:{rerank_docs}")
    return rerank_docs[:topk]



def node_rerank(state):
    """
    节点功能：使用 Cross-Encoder 模型对 RRF 后的结果进行精确打分重排。
    """
    print("---Rerank处理---")
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    # 将rrf 和 mcp 结果合并
    # 1. 非同源路的结果合并 （rrf + mcp） 捏到一个集合中
    """
      [
         rrf = {id:chunk_id,distance:0.x,entity:{chunk_id,content,title}}
         mcp = {snippet: 内容,title:标题,url:关联的文章或者图片的地址}
         {
            text:内容 snippet content,
            chunk_id: chunk_id rrf有  mcp None,
            title: title ,
            url : rrfNone mcp url ,
            source: web -> mcp  || local -> rrf 
         }
      ]

    """
    doc_list  = merge_rrf_mcp(state)

    # 启用rerank进行精确打分重排
    rerank_docs = rerank(doc_list,state)

    # 启动算法进行断崖处理
    final_doc =topk_and_gap(rerank_docs)
    # 将精排结果写回state，供下游 answer_output 使用
    state["reranked_docs"] = final_doc
    # ...
    add_done_task(state['session_id'], sys._getframe().f_code.co_name, state.get("is_stream"))
    return state