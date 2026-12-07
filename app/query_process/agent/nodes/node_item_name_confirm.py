import json
import time
import sys

from langchain_core.messages import HumanMessage
from pymilvus import AnnSearchRequest

from app.clients.milvus_utils import get_milvus_client, create_hybrid_search_requests, hybrid_search
from app.conf.milvus_config import milvus_config
from app.core.load_prompt import load_prompt
from app.core.logger import logger
from app.clients.mongo_history_utils import get_recent_messages, save_chat_message
from app.lm.embedding_utils import generate_embeddings
from app.lm.lm_utils import get_llm_client
from app.query_process.agent.state import QueryGraphState
from app.utils.task_utils import add_running_task, add_done_task


def llm_item_name_and_rewrite_query(state:QueryGraphState, history_chats:list):
    logger.info(f"---llm_item_name_and_rewrite_query---开始处理")
#   准备提示词
    history_texts = ""
    for chat in history_chats:
        history_texts += f"聊天角色{chat['role']}，回答内容：{chat['text']}，重写问题：{chat['rewritten_query']},关联主体： {','.join(chat['item_names'])},时间： {chat['ts']}\n"
    prompt = load_prompt("rewritten_query_and_itemnames",history_texts=history_texts,query=state['original_query'])
    llm = get_llm_client(json_mode=True)
    message = [HumanMessage(content=prompt)]
    response = llm.invoke(message)
    content = response.content
    if not isinstance(content, str):
        content = str(content)
    if content.startswith("```json"):
        content = content.replace("```json", "").replace("```", "")
    content = content.strip()
    # LLM输出不稳定，必须做JSON解析兜底：解析失败时退回"未提取到商品名 + 原始问题"
    try:
        dict_content = json.loads(content)
        if not isinstance(dict_content, dict):
            raise ValueError("LLM返回的不是JSON对象")
    except (json.JSONDecodeError, ValueError, TypeError) as e:
        logger.warning(f"LLM返回内容无法解析为JSON，使用兜底结果。原文前200字：{content[:200]}")
        dict_content = {"item_names": [], "rewritten_query": state["original_query"]}
    if "item_names" not in dict_content:
        dict_content["item_names"] = []
    if "rewritten_query" not in dict_content:
        dict_content["rewritten_query"] = state["original_query"]
    # 封装返回
    logger.info(f"已经完成问题的重写和item_name的提取！ 结果为：{dict_content}")
    return dict_content


def query_embedding_item_names(item_names):
    """
        查询向量数据库！ 进行item_name的确定
       :param item_names: 模型提取的item_name可能不准！
       :return:
              [{extracted:模型item_name,matches:[{item_name:xx,score:0.9...}]}]
       """
    final_results = []
    #   连接milvus客户端
    milvus_client = get_milvus_client()
    #     开始进行向量化
    logger.info("开始进行向量化")
    embeddings = generate_embeddings(item_names)
    for index, item_name in enumerate(item_names):
        # 1. 获取当前item_name对应的向量
        dense_vector = embeddings["dense"][index]
        sparse_vector = embeddings["sparse"][index]
        # 拼接对应的AnnSearchRequest
        reqs = create_hybrid_search_requests(
            dense_vector=dense_vector,
            sparse_vector=sparse_vector
        )
        response = hybrid_search(
            client=milvus_client,
            collection_name=milvus_config.item_name_collection,
            reqs=reqs,
            ranker_weights=(0.8, 0.2),
            norm_score=True  # 0 - 1
        )
        """
            [
              [
                {id:xx , distance: 0.x,entity:{item_name:xxx} } ,
                {id:xx , distance: 0.x,entity:{item_name:xxx} } 
               ]
            ]
          """
        matches = []
        #         解析对应结果
        for hit in response[0]:
            entity = hit.get("entity", {})
            item_name = entity.get("item_name", "")
            score = hit.get("distance", 0)
            if item_name:
                matches.append({
                    "item_name": item_name,
                    "score": score
                })
        #提取查询结果封装返回的数据格式
        final_results.append({
            "extracted": item_name,
            "matches": matches
        })
    logger.info(f"查询向量数据库结果为：{final_results}")
    return final_results


def confirmed_and_optional_item_name(query_milvus_results):
    """
    将查询的结果进行分区处理 分为确定集合 和 可选集合
    :param query_milvus_results:
    :return:
    """
    # [{extracted:模型item_name,matches:[{item_name:xx,score:0.9...}]}] 元数据
    # [{extracted:模型item_name,matches:[{item_name:xx,score:0.9...}]}]
    # 高分 0.85 确定集合
    # 低分 0.6 可选集合
    # 低于0.60 抛弃
    confirmed_item_names = []  # 确定集合
    options_item_names = []  # 可选集合
    for meta in query_milvus_results:
        # 取出元数据中的 extracted_name 和 matches
        extracted_name = meta["extracted"]
        matches = meta["matches"]
        # 对marches 分数进行排序
        matches.sort(key=lambda x: x.get("score", 0), reverse=True)
        high_score = []  # 高分确定集合
        low_score = []  # 低分可选集合
        high_score = [x for x in matches if x.get("score", 0) > 0.85]
        low_score = [x for x in matches if 0.6 < x.get("score", 0) <= 0.85]
#       判断 item_names 大小 如果等于一直接取第一个
        if len(high_score) == 1:
            confirmed_item_names.append(high_score[0]["item_name"])
            continue
        if len(high_score) > 1:
            # 有多个高分 则优先考虑 名字相同的
            same_item_names = None
            for match in high_score:
                if match["item_name"] == extracted_name:
                    same_item_names = match
                    confirmed_item_names.append(same_item_names.get("item_name"))
                    break
            if  same_item_names is None:
                # 若没有相对item_name 则取分数最高的一个
                confirmed_item_names.append(high_score[0]["item_name"])
                continue
        if len(low_score) > 0:
            # 若没有确定集合 则从可选集合中选择分数最高的两个
            for item in low_score[:2]:
                options_item_names.append(item["item_name"])
                continue
        logger.info(f"没有匹配的item_name，忽略：{extracted_name}")
    # 处理返回结果 去重复
    result = {
        "confirmed_item_names": list(set(confirmed_item_names)),
        "options_item_names": list(set(options_item_names))
    }
    logger.info(f"确定集合：{result}")
    return result


def deal_list(result_items,state,rewritten_query,history_chats):
    """
    根据 判断 确定集合 还是 可选集合 选择返回结果
    :param result_items:
    :return:
    """
#     提取数据
    confirmed_item_names = result_items["confirmed_item_names"]
    options_item_names = result_items["options_item_names"]
#     如果是确定集合 则返回 确定集合
    if len( confirmed_item_names)>0:
        state["item_names"] = confirmed_item_names
        state["rewritten_query"] = rewritten_query
        state["history_chats"] = history_chats
        # 如果存在答案 则删除
        if "answer" in state:
            del state["answer"]
        # 已确认商品名，直接返回，不再走可选集合分支（避免覆盖answer）
        return state
    #  确定集合没数据 考虑可选集合
    if len(options_item_names)>0:
        option_names = "、".join(options_item_names)
        answer = f"您是想咨询以下哪个商品：{option_names}?请下次提问明确商品名称！！\n"
        state["answer"] = answer
        logger.info(f"有可选的item_name:{options_item_names}")
        return state
    # 4. 确认和可选集合都没数据 （处理）
    answer = "没有匹配的商品名，请重新提问！！"
    state['answer'] = answer
    logger.info(f"没有匹配的的item_name")
    return state



def node_item_name_confirm(state):
    """
    节点功能：确认用户问题中的核心商品名称。
    输入：state['original_query']
    输出：更新 state['item_names']
    """
    print(f"---node_item_name_confirm---开始处理")
    # 记录任务开始
    add_running_task(state["session_id"], sys._getframe().f_code.co_name,state["is_stream"])
    session_id = state['session_id']
    # 获取历史聊天记录 最近10条
    history_chats = get_recent_messages(session_id=session_id,limit=10)

    #      3. 利用模型lm -> 1. 提取item_names  2.重写提问内容
    #  参数： state["original_query"] || history_chats
    #  响应： { item_names : [] , rewritten_query : str }
    #  1. 为啥问题要重写？
    """
       1. 消除指代歧义    他 Ta 它 不明确！  明确查询主体 item_name
       2. 补全上下文     他的问题需要有历史记录支持！ 
       3. 去掉口语和冗余  同学们 同志们  为啥 咋弄 完犊子了 
       4. 润色问题增加召回率  模型查询的时候也会更精准
    """
    item_names_and_rewritten_query =llm_item_name_and_rewrite_query(state, history_chats )
    item_names = item_names_and_rewritten_query.get("item_names", [])
    rewritten_query = item_names_and_rewritten_query.get("rewritten_query", "")
    if item_names:
        # 进行向量化查询
        # 返回类型
        # [{extracted:模型item_name,matches:[{item_name:xx,score:0.9...}]}]
        query_milvus_results = query_embedding_item_names(item_names)

    #     将查询的结果进行分区处理 分为确定集合 和 可选集合
        # result = { 返回类型
        #         "confirmed_item_names":list(set(confirmed_item_names)),
        #         "options_item_names":list(set(options_item_names))
        #     }
        #
        result_items = confirmed_and_optional_item_name(query_milvus_results)

    #    判断查询结果为确定集合 还是可选集合 在选择是否返回 答案
        state = deal_list(result_items,state,rewritten_query,history_chats)
    else:
        # LLM未提取到任何商品名：必须显式设置answer，
        # 否则 node_route 会因 answer 为空继续走检索（用空 item_names 构造 Milvus 表达式），
        # 最终导致空上下文作答（"用户问题未提供具体内容"）
        state["answer"] = "没有匹配的商品名，请重新提问！！"
        logger.info("未提取到item_name，直接提示用户重新提问")

        # 保存当前聊天记录
    message_id = save_chat_message(session_id=session_id,
                                   role="user",
                                   text=state['original_query'],
                                   rewritten_query=state.get("rewritten_query", ""),
                                   item_names=state.get("item_names", []),
                                   image_urls=state.get("image_urls", []))
    # 记录任务结束
    add_done_task(state["session_id"], sys._getframe().f_code.co_name,state["is_stream"])
    print(f"---node_item_name_confirm---处理结束")

    # 返回需要写回 LangGraph state 的字段（不能返回硬编码的"示例商品"，否则会覆盖真实识别结果）
    return {
        "item_names": state.get("item_names", []),
        "rewritten_query": state.get("rewritten_query", ""),
        "answer": state.get("answer", ""),
        "history_chats": state.get("history_chats", []),
    }
if __name__ == "__main__":
    # 模拟输入状态
    mock_state = {
        "session_id": "test_session_001",
        "original_query": "数字万用表RS-12使用方式？",
        "is_stream": False
    }

    print(">>> 开始测试 node_item_name_confirm...")
    try:
        # 运行节点
        result_state = node_item_name_confirm(mock_state)

        print("\n>>> 测试完成！最终状态:")
        print(json.dumps(result_state, indent=2, ensure_ascii=False,default=str))

        # 简单验证
        if result_state.get("item_names"):
            print(f"\n[PASS] 成功提取并确认商品名: {result_state['item_names']}")
        else:
            print(f"\n[WARN] 未确认到商品名 (可能是向量库无匹配或LLM未提取)")

    except Exception as e:
        logger.exception("==========")