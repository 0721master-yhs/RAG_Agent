import os
import re
import sys
import base64
from pathlib import Path
from typing import Dict, List, Tuple
from collections import deque

# MinIO相关依赖
from minio import Minio
from minio.deleteobjects import DeleteObject

# 【核心改造1：移除原生OpenAI，导入LangChain工具类和多模态消息模块】
from app.clients.minio_utils import get_minio_client
from app.import_process.agent.state import ImportGraphState
from app.utils.task_utils import add_running_task, add_done_task
# LLM客户端工具类（核心复用，替换原生OpenAI调用）
from app.lm.lm_utils import get_llm_client
# LangChain多模态依赖（消息构造+异常捕获）
from langchain.messages import HumanMessage
from langchain_core.exceptions import LangChainException
# 项目配置
from app.conf.minio_config import minio_config
from app.conf.lm_config import lm_config
# 项目日志工具（统一使用）
from app.core.logger import logger
# api访问限速工具
from app.utils.rate_limit_utils import apply_api_rate_limit
# 提示词加载工具
from app.core.load_prompt import load_prompt

# MinIO支持的图片格式集合（小写后缀，统一匹配标准）
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
def is_supported_image(filename: str) -> bool:
    """
    判断文件是否为MinIO支持的图片格式（后缀不区分大小写）
    :param filename: 文件名（含后缀）
    :return: 支持返回True，否则False
    """
    return os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS


def get_md_content(state)->Tuple[str, Path, Path]:
    md_path = state["md_path"]
    md_content = state["md_content"]
    # 判断该字符串是否为空
    if not md_path:
        raise ValueError("Markdown文件路径不能为空")
    md_path_obj = Path(md_path)
    # 判断该路径是否存在
    if not md_path_obj.exists():
        raise FileNotFoundError("Markdown文件路径不存在")
#     判断md_content,path是否存在
#     存在，该文件为pdf->md
    if not state["md_content"]:
    # 不存在
        with open(state["md_path"], "r", encoding="utf-8") as f:
            md_content = f.read()
            state["md_content"] = md_content

    images_path_obj =Path(state["md_path"]).parent/"images"
    return md_content, md_path_obj, images_path_obj


def get_image_context(md_content, image_file,limit =100)->Tuple[str, str]|None:
        content = None
#     获取图片在md文件这种的位置，并获取他的上下文
#         通过正则表达式获取它的位置
        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file.name) + r".*?\)")
        items = list(pattern.finditer(md_content))
        if not items:
            return None
        if item := items[0]:
            start,end = item.span()
#             获取上文
            pre_content = md_content[max(start-limit,0):start]
            post_content = md_content[end:(min(end+limit,len(md_content)))]
            content =(pre_content, post_content)

        if content:
            logger.info(
                f"图片：{image_file} ，截取上下文：{content}")
            return content





def scan_images(md_content, images_path_obj):
    """
       进行md中图片识别，并且截取图片对应的上下文环境
       :param md_content:
       :param images_dir_obj:
       :return:  [(图片名，图片地址，上下元组())]
       """
    targets = []

#     需要遍历图片文件夹里的图片
    for image_file in images_path_obj.iterdir():
#         判断是否为为图片
        if not is_supported_image(image_file.name):
            logger.warning(f"图片文件夹中包含非图片文件: {image_file}")
            continue
#         获取上下文
        context_data = get_image_context(md_content, image_file)
        if not context_data:
            logger.warning(f"图片：{image_file} ,在md文件中未使用")
            continue
        targets.append((image_file.name, image_file, context_data))

    return targets


def generate_image_summaries(targets, stem):
    """
       获取图片的内容描述！ 利用视觉模型！
       :param targets: [(图片名.xxx,图片地址,(上文,下文))，(图片名.xxx,图片地址,(上文,下文))]
       :param stem:  文件夹的名字  md名称 output / h180xxxx /  h180xxxx.md  | images
       :return: {图片名.xx : 总结和描述 , 图片名.xx : 总结和描述 , 图片名.xx : 总结和描述 ,图片名.xx : 总结和描述....}
       """
    llm = get_llm_client(lm_config.llm_model)
    summaries = {}
    requests = deque()
    for image_name, image_path, context_data in targets:
        # 提示词
        apply_api_rate_limit(requests, max_requests=9)
        prompt = load_prompt("image_summary", image_content = context_data, root_folder = stem)
        with open(image_path, "rb") as f:
            base64_image = base64.b64encode(f.read()).decode("utf-8")
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            # 直接放图片的网络地址 "url": "https://help-static-aliyun-doc.aliyuncs.com/file-manage-files/zh-CN/20241022/emyrja/dog_and_girl.jpeg"
                            # base64图片转后的字符串  jpg -> image/jpeg
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        },
                    },
                    {"type": "text", "text": f"{prompt}"},
                ],
            },
        ]
        summary = llm.invoke(messages).content.strip().replace("\n", "")
        summaries[image_name] = summary
        logger.info(f"图片：{image_name} ，总结描述：{summary}")
    logger.info(f"总结图片，获取结果：{summaries}")
    return summaries


def upload_images_and_replace_md(summaries, targets, stem, md_content):
    """
    上传图片到MinIO并替换Markdown内容中的图片链接
    :param summaries: 图片总结描述
    :param targets: （图片名，源地址(上文，下文))
    :param stem: 文件名
    :param md_content: Markdown内容
    :return: 更新后的Markdown内容
    """
    minio_client = get_minio_client()
#    首先需要删除桶中的对象,需要查询删除桶中的对象
    objects_list = minio_client.list_objects(minio_config.bucket_name, prefix=f"{minio_config.minio_img_dir[1:]}/{stem}",
                                        recursive=True)
    objects_list = [DeleteObject(o.object_name) for o in objects_list]
    errors = minio_client.remove_objects(minio_config.bucket_name, objects_list)
    for error in errors:
        logger.error(f"删除失败，错误信息：{error}")
    logger.info(f"删除图片成功, 本次删除{len(objects_list)}张图片")
    images_url = {}
    for image_name, image_path, _ in targets:
        try:
            object_name = f"{minio_config.minio_img_dir[1:]}/{stem}/{image_name}"
            minio_client.fput_object(
                bucket_name=minio_config.bucket_name,
                object_name=object_name,
                file_path=str(image_path),
            )
            images_url[image_name] = f"http://{minio_config.endpoint}/{minio_config.bucket_name}/{object_name}"
            logger.info(f"完成图片{image_name}上传，访问地址为：{images_url[image_name]}")
        except Exception as e:
            logger.error(f"上传图片失败，错误信息：{e}")
#        # summaries = 图片名: 描述
    #     # images_url= 图片名：url地址
    #     # 汇总： {图片名:(描述,url地址)}
    images_summaries = {}
    for image_name, summary in summaries.items():
        if url := images_url.get(image_name):
            images_summaries[image_name] = (summary, url)
            logger.info(f"图片：{image_name} ，总结描述：{summary}，访问地址为：{url}")
#         通过正则表达式将图片替换为新的图片
    if images_summaries:
        for image_name, (summary, url) in images_summaries.items():
            rep = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_name) + r".*?\)")
            md_content = re.sub(rep, f"![{summary}]({url})", md_content)
    return md_content


def replace_and_save_md(new_md_content, md_path_obj):
    """
    将新的md文档内容备份到本地磁盘中，并且保存
    :param new_md_content:
    :param md_path_obj:
    :return:
    """
    new_md_path = os.path.splitext(md_path_obj)[0] + "_new.md"
    with open(new_md_path, "w", encoding="utf-8") as f:
        f.write(new_md_content)
    logger.info(f"新的md文档内容已保存到：{new_md_path}")
    return new_md_path


def node_md_img(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 图片处理 (node_md_img)
    为什么叫这个名字: 处理 Markdown 中的图片资源 (Image)。
    未来要实现:
    1. 扫描 Markdown 中的图片链接。
    2. 将图片上传到 MinIO 对象存储。
    3. 调用多模态模型生成图片描述。
    4. 替换 Markdown 中的图片链接为 MinIO URL。
    """

    function_name = sys._getframe().f_code.co_name
    add_running_task(state["task_id"], function_name)
    logger.info(f">>> 开始执行任务节点[{function_name}],state状态为:{state}")
    # 从state中读取markdown的文件路径和上下文
    md_content, md_path_obj, images_path_obj = get_md_content(state)
    # md文件不存在图片则直接返回
    if not images_path_obj.exists():
        # 提前返回也要标记完成，否则"Markdown图片处理"会一直挂在running列表
        add_done_task(state["task_id"], function_name)
        return state
#     存在图片 对图片进行识别 获取上下文
    targets = scan_images(md_content, images_path_obj)

    # 结合图片上下文内容总结图片和处理

    summaries = generate_image_summaries(targets,images_path_obj)

    # 上传图片minio以及更新md的内容
    # 参数：minio_client | | {图片名: 总结, ......} | | [(图片名, 图片地址, (上文, 下文))](minio) | | md_content
    # 旧 | | md文件的名称（提示词中
    # md文件名就是存储图片images的文件名）
    # 响应：new_md_content
    new_md_content = upload_images_and_replace_md(summaries,targets,md_path_obj.stem,md_content)
    # 将替换后的内容写回state和md文件，供后续节点使用
    new_md_path = replace_and_save_md(new_md_content, md_path_obj)
    state["md_path"] = new_md_path
    state["md_content"] = new_md_content
    add_done_task(state["task_id"], function_name)


    return state
if __name__ == "__main__":
    """本地测试入口：单独运行该文件时，执行MD图片处理全流程测试"""
    from app.utils.path_util import PROJECT_ROOT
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
            "md_content": ""
        }
        logger.info("开始本地测试 - MD图片处理全流程")
        # 执行核心处理流程
        result_state = node_md_img(test_state)
        logger.info(f"本地测试完成 - 处理结果状态：{result_state}")



