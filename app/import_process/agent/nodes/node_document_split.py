import re
import json
import os
import sys
# 统一类型注解，避免混用any/Any
from typing import List, Dict, Any, Tuple
# LangChain文本分割器（标注核心用途，便于理解）
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 项目内部工具/状态/日志导入（保持原有路径）
from app.utils.task_utils import add_running_task, add_done_task
from app.import_process.agent.state import ImportGraphState
from app.core.logger import logger  # 项目统一日志工具，核心替换print

# --- 配置参数 (Configuration) ---
# 单个Chunk最大字符长度：超过则触发二次切分（适配大模型上下文窗口）
DEFAULT_MAX_CONTENT_LENGTH = 2000
# 短Chunk合并阈值：同父标题的短Chunk会被合并，减少碎片化
MIN_CONTENT_LENGTH = 500


def get_md_content(state):
    md_content = state["md_content"]
    if not md_content:
        raise ValueError("md_content为空，请检查文件路径是否正确")
    """
          window \r\n
          linux/mac \n
          老mac   \r
      """
    md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")
    file_title = state.get("file_title", "default_title")
    return md_content, file_title


def split_bt_title(md_content, file_title):
    """
    根据标题进行切分
    :param md_content:
    :param file_title:
    :return:
    """
    pattern = re.compile(r'^\s*#{1,6}\s+.+')
    lines = md_content.split("\n")
    sections = [] #最终的切分结果 字典
    current_title = ""
    current_lines = []
    title_count = 0
    for line in lines:
#       清除每行文本中的空包字符
        strip_line = line.strip()
        is_block_code = False
#       判断当前行是否属于代码块
        if strip_line.startswith("```") or strip_line.startswith("~~~"):
#             属于代码块
            is_block_code = True
            current_lines.append(line)
            continue
#       判断当前行是否为标题行
        if not is_block_code and pattern.match(strip_line):
#           当前行为标题行
            if current_lines:
                # 只有非第一次出现标题行时
                sections.append({"title": current_title,
                                 "content": "\n".join(current_lines),
                                 "file_title": file_title})
            current_title = strip_line
            current_lines = [current_title]
            title_count +=1
        else:
            current_lines.append(line)
#     最后一次循环，处理剩余内容
    if current_lines:
        sections.append({"title": current_title,
                         "content": "\n".join(current_lines),
                         "file_title": file_title})
    logger.info(f"已经完成chunks的语义粗切！识别chunk数量：{title_count},切片内容:{sections}")
    return sections,title_count,len(lines)


def split_long_section(section, max_length):
    # 首先判断切片是否过长
    if len(section["content"]) < max_length:
        return None
#     切片过长，进行切片
    splitter =RecursiveCharacterTextSplitter(
        chunk_size=max_length, #切割每块的最大长度！ 永远不可能大于这个值！！ 500
        chunk_overlap=100, #下次的重叠长度 900   0-500 400-900
        separators=['\n\n', '\n', '。', '！',"；"," "] #切割的符号（什么节点切割）
    )
    sub_sections = []
    for index, chunk in enumerate(splitter.split_text(section["content"]), start=1):
        text = chunk.strip()
        title = f"{section.get('title')}_{index}"
        parent_title = section.get('title')
        part = index
        file_title = section.get("file_title")
        sub_sections.append({"title": title,
                             "content": text,
                             "parent_title": parent_title,
                             "part": part,
                             "file_title": file_title})
    return sub_sections


def merge_short_sections(final_sections, min_length):
    """
    合并短切片
    :param final_sections:
    :param min_length:
    :return:
    """
    merge_sections = []
    pre_section = None
    for section in final_sections:
        if pre_section is None:
            pre_section = section
            continue
        is_short_section = len(pre_section["content"]) < min_length
        is_parent_title = pre_section.get("parent_title") and pre_section.get("title") == section.get("title")
        if is_short_section and is_parent_title:
            #父标题一样 长度小于最小值 合并
            pre_section["content"] += "\n" + section["content"]
            pre_section['part'] = section.get('part')
        else:
            merge_sections.append(pre_section)
            pre_section = section
    # 最后一块未合并
    if pre_section is not  None:
        merge_sections.append(pre_section)
    return merge_sections



def refine_split(sections, max_length, min_length):
     """
     对sections进行再次细分
     小于 MIN_CONTENT_LENGTH的进行合并
     大于 DEFAULT_MAX_CONTENT_LENGTH的进行细分
     :param sections:
     :param DEFAULT_MAX_CONTENT_LENGTH:
     :param MIN_CONTENT_LENGTH:
     :return: final_sections
     """
     final_sections = []
     for section in sections:
         # 切片过长，需要进一步细分
         sub_sections = split_long_section(section, max_length)
         if sub_sections:
             final_sections.extend(sub_sections)
         else:
             # 切片未超长，直接保留原切片
             final_sections.append(section)
#    切的太碎了，需要合并
     final_sections = merge_short_sections(final_sections, min_length)
#     需要补全参数 parent_title 和 part
     for section in final_sections:
         section["parent_title"] = section.get("parent_title") or section.get("title")
         section["part"] = section.get("part") or 1
     return final_sections


def backup_file_path(state, sections):
    local_dir = state.get("local_dir")
    backup_path = os.path.join(local_dir, "chunk.json")
    with open(backup_path, 'w', encoding='utf-8') as f:
        json.dump(sections,#写入的数据
                  f,#写出的位置
                  ensure_ascii=False,#中文直接原文存储
                  indent=4)#json的带有缩进
    logger.info(f"已将切分结果备份到本地文件")


def node_document_split(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 文档切分 (node_document_split)
    为什么叫这个名字: 将长文档切分成小的 Chunks (切片) 以便检索。
    未来要实现:
    参数校验
1.  **获取输入 (Step 1)**: 从 `state` 中提取 Markdown 内容、文件标题等输入数据。
2.  **标题初切 (Step 2)**: 基于 Markdown 标题语法（#）进行第一轮粗略切分，保留层级结构。
3.  **无标题兜底 (Step 3)**: 处理无标题的纯文本文件，避免丢失内容。
4.  **精细化处理 (Step 4)**: 对过长的 Chunk 进行递归切分（按段落/句子），对过短的 Chunk 进行合并。
5.  **打印统计 (Step 5)**: 输出切分结果的统计信息。
6.  **备份与更新 (Step 6)**: 将切分结果更新到 `state` 并备份到本地 JSON 文件。
    """
    function_name = sys._getframe().f_code.co_name
    add_running_task(state["task_id"], function_name)
    try:
        logger.info(f">>> 开始执行任务节点[{function_name}],state状态为:{state}")
        # 1.从 `state` 中提取 Markdown 内容、文件标题等输入数据。
        md_content, file_title = get_md_content(state)
        # 2.标题初切 (Step 2)**: 基于 Markdown 标题语法（#）进行第一轮粗略切分，保留层级结构。
        sections,title_count,lines_count = split_bt_title(md_content, file_title)
    # 3.  **无标题兜底 (Step 3)**: 处理无标题的纯文本文件，避免丢失内容。
        if lines_count == 0:
            sections.append({"title": file_title,
                             "content": md_content,
                              "file_title": file_title})
    #精细化处理 (Step 4)**: 对过长的 Chunk 进行递归切分（按段落/句子），对过短的 Chunk 进行合并
        final_sections = refine_split(sections, DEFAULT_MAX_CONTENT_LENGTH, MIN_CONTENT_LENGTH)
    #5.  **更新 state (Step 5)**: 将切分结果写入 state 的 chunks 字段，供后续节点消费
        state["chunks"] = final_sections
    #6.  **备份与更新 (Step 6)**: 将切分结果备份到本地 JSON 文件。
        backup_file_path(state, final_sections)
    except Exception as e:
        logger.error(f"任务节点[{function_name}]切片执行错误:{e}")
        raise e
    finally:
        logger.info(f"<<< 任务节点[{function_name}]切片执行完成，state状态为:{state}")
        add_done_task(state["task_id"], function_name)


    return state
if __name__ == '__main__':
    """
    单元测试：联合node_md_img（图片处理节点）进行集成测试
    测试条件：1.已配置.env（MinIO/大模型环境） 2.存在测试MD文件 3.能导入node_md_img
    测试流程：先运行图片处理→再运行文档切分，验证端到端流程
    """

    """本地测试入口：单独运行该文件时，执行MD图片处理全流程测试"""
    from app.utils.path_util import PROJECT_ROOT
    from app.import_process.agent.nodes.node_md_img import node_md_img

    logger.info(f"本地测试 - 项目根目录：{PROJECT_ROOT}")

    # 测试MD文件路径（需手动将测试文件放入对应目录）
    test_md_name = os.path.join(r"output\hak180产品安全手册", "hak180产品安全手册.md")
    test_md_path = os.path.join(PROJECT_ROOT, test_md_name)

    # 校验测试文件是否存在
    if not os.path.exists(test_md_path):
        logger.error(f"本地测试 - 测试文件不存在：{test_md_path}")
        logger.info("请检查文件路径，或手动将测试MD文件放入项目根目录的output目录下")
    else:
        # 构造测试状态对象，模拟流程入参
        test_state = {
            "md_path": test_md_path,
            "task_id": "test_task_123456",
            "md_content": "",
            "file_title": "hak180产品安全手册",
            "local_dir":os.path.join(PROJECT_ROOT, "output"),
        }
        logger.info("开始本地测试 - MD图片处理全流程")
        # 执行核心处理流程
        result_state = node_md_img(test_state)
        logger.info(f"本地测试完成 - 处理结果状态：{result_state}")
        logger.info("\n=== 开始执行文档切分节点集成测试 ===")

        logger.info(">> 开始运行当前节点：node_document_split（文档切分）")
        final_state = node_document_split(result_state)
        final_chunks = final_state.get("chunks", [])
        logger.info(f"✅ 测试成功：最终生成{len(final_chunks)}个有效Chunk{final_chunks}")