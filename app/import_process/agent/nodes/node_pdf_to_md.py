import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import requests

from app.conf.mineru_config import mineru_config
from app.core.logger import logger
from app.import_process.agent import state
from app.import_process.agent.state import ImportGraphState, create_default_state
from app.utils.path_util import PROJECT_ROOT
from app.utils.task_utils import add_done_task, add_running_task


# 参数校验
def validate_paths(state):
    """
    参数校验
    :param state:
    :return:
    """
#     字符串层面判断路径是否为空
    pdf_path= state.get("pdf_path")
    output_dir= state.get("local_dir")
    if not pdf_path:
        logger.error(f"传入的{pdf_path}路径为空，无法继续解析")
        raise ValueError(f"传入的{pdf_path}路径为空，无法继续解析")
    if not output_dir:
        logger.error("传入的输出目录为空,已给与默认值")
        output_dir = str(PROJECT_ROOT/"output")
    pdf_path_obj = Path(pdf_path)
    output_dir_obj = Path(output_dir)
    if not pdf_path_obj.exists():
        logger.error(f"传入的{pdf_path_obj }路径不存在,请检查路径是否输入正确")
        raise FileNotFoundError(f"传入的{pdf_path_obj }路径不存在,请检查路径是否输入正确")
    if not output_dir_obj.exists():
        logger.error(f"传入的{output_dir_obj}路径不存在,已为其创建了文件夹   ")
        output_dir_obj.mkdir(parents=True, exist_ok=True)
    return pdf_path_obj, output_dir_obj

def upload_and_poll(pdf_path_obj)->str:
#     请求上文文件路径

    token = mineru_config.api_key
    get_up_url = f"{mineru_config.base_url}/file-urls/batch"
    header = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}"
    }
    data = {
        "files": [
            {"name": f"{pdf_path_obj.name}", "data_id": "abcd"}
        ],
        "model_version": "vlm"
    }

    response = requests.post(get_up_url, headers=header, json=data)
    result = response.json()
    if response.status_code != 200 or result["code"] != 0 :
        logger.error(f"[upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确！")
        raise RuntimeError(f"[upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确！")
    # 获取任务id和文件上传地址
    batch_id = result["data"]["batch_id"]
    up_url = result["data"]["file_urls"][0]
    http_session = requests.Session()
    http_session.trust_env = False # 1.禁止走代理 2. 复用请求对象
    # 读取文件并将文件上传到该地址当中
    try:
        with open(pdf_path_obj,'rb') as f:
            file_data = f.read()
            # 上传文件并获取返回状态码
        res_upload = http_session.put(url=up_url, data=file_data)
        if res_upload.status_code != 200:
            logger.error(f"[upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确！")
            raise RuntimeError(f"[upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确！")
    except Exception as e:
        raise RuntimeError(f"[upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确！")
    finally:
        http_session.close()
    url = f"{mineru_config.base_url}/extract-results/batch/{batch_id}"
    # 轮询 600s ,每次轮询等待3s
    poll_interval = 3
    timeout_seconds = 600  # 超时时间设置为600秒
    start_time = time.time()  #记录当前时间
    logger.info(f"[upload_and_poll]开始轮询获取解析结果")
    count = 0
    while True:
        logger.info(f"[upload_and_poll]轮询次数:{count}")
        if time.time() - start_time > timeout_seconds:
            logger.error(f"[upload_and_poll]请求minerU解析接口超时，请检查输入文件路径是否正确！")
            raise RuntimeError(f"[upload_and_poll]请求minerU解析接口超时，请检查输入文件路径是否正确！")
        res = requests.get(url, headers=header)
        if res.status_code != 200:
            if 500 <= res.status_code < 600:
                time.sleep(poll_interval)
                continue
            logger.error(f"[upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确！")
            raise RuntimeError(f"[upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确！")
        #获取本次解结果
        result = res.json()
        extract_result = result["data"]["extract_result"][0]
        if result["code"] != 0:
            logger.error(f"[upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确！")
            raise RuntimeError(f"[upload_and_poll]请求minerU解析接口失败，请检查输入文件路径是否正确！")
        elif extract_result["state"] == "done":
            logger.info(f"[upload_and_poll]请求minerU解析接口成功！")
            full_zip_url = extract_result["full_zip_url"]
            return  full_zip_url
        else:
            #解析未完成，继续等待循环等待解析\
            logger.info(f"{result["code"]},{extract_result["state"]}")
            count+=1
            time.sleep(poll_interval)

def download_and_extract(zip_url, local_dir_obj, stem)->str:
    """
    下载并提取zip包
    :param zip_url:
    :param local_dir_obj:
    :param stem:
    :return:
    """
    #根据压缩包地址下载文件
    response = requests.get(zip_url)
    if response.status_code != 200:
        logger.error(f"[download_and_extract]下载文件失败，请检查文件输入路径是否正常！")
        raise RuntimeError(f"[download_and_extract]下载文件失败，请检查文件输入路径是否正常！")
    zip_path = local_dir_obj / f"{stem}_result.zip"
    with open(zip_path, "wb") as f:
        f.write(response.content)
        logger.info(f"[download_and_extract]下载文件成功，文件保存在:{zip_path}")
    extract_path = local_dir_obj / stem
#    解压 解压前需要清空原目录的内容
    if extract_path.exists():
        # 递归删除目录下的内容，包括自己
        shutil.rmtree(extract_path)
    #      创建解压到的目录
    extract_path.mkdir(parents=True, exist_ok=True)
#    开始解压
    with zipfile.ZipFile(zip_path, 'r') as zip_file_obj:
        zip_file_obj.extractall(extract_path)
    logger.info(f"[download_and_extract]解压文件成功，文件保存在:{extract_path}")
#     获得解压后的md文件
    md_file_list = list(extract_path.rglob("*.md"))
    if not md_file_list:
        logger.error(f"[download_and_extract]解压后未找到md文件，请检查文件输入路径是否正常！")
        raise RuntimeError(f"[download_and_extract]解压后未找到md文件，请检查文件输入路径是否正常！")
    md_target_file = None
    for md_file in md_file_list:
        logger.info(f"[download_and_extract]正在处理MD文件:{md_file.name}")
        # 首先判断文件名是否匹配
        # 优先级1：与PDF纯名称完全同名的MD文件
        if md_file.stem == stem:
            md_target_file = md_file
            break
            # 优先级2：MinerU默认生成的full.md（不区分大小写）
        if not md_target_file:
            if md_file.name.lower() == "full.md":
                 md_target_file = md_file
            break
            # 优先级3：兜底取第一个MD文件,与PDF纯名称完全同名，full.md也不存在
    if not md_target_file:
        md_target_file = md_file_list[0]
        logger.info(f" 未匹配到前两级目标，兜底取第一个MD文件 {md_target_file.name}")
    if md_target_file.stem != stem:
        logger.info(f"文件名与{stem}不一样，进行文件重命名")
        new_md_path = md_target_file.with_name(f"{stem}.md")
        try:

            # 在磁盘中进行重命名
            md_target_file.rename(new_md_path)
            md_target_file = new_md_path
        except Exception as e:
            logger.error(f"[download_and_extract]文件重命名失败，重命名失败，继续使用原文件名！")
            raise RuntimeError(f"[download_and_extract]文件重命名失败，重命名失败，继续使用原文件名！")

    final_file_path = md_target_file.resolve()
    logger.info(f"[download_and_extract]获取的md文件路径为:{final_file_path}")
    return final_file_path

def node_pdf_to_md(state: ImportGraphState) -> ImportGraphState:
    """
    节点: PDF转Markdown (node_pdf_to_md)
    为什么叫这个名字: 核心任务是将 PDF 非结构化数据转换为 Markdown 结构化数据。
    未来要实现:
    1. 调用 MinerU (magic-pdf) 工具。
    2. 将 PDF 转换成 Markdown 格式。
    3. 将结果保存到 state["md_content"]。
    """
    function_name = sys._getframe().f_code.co_name
    logger.info(f">>> 开始执行任务节点[{function_name}],state状态为:{state}")
    add_running_task(state["task_id"], function_name)
    try:
        #进行参数校验
        pdf_path_obj, output_dir_obj = validate_paths(state)
    #   调用minerU进行pdf的解析 返回一个下载地址
        zip_url = upload_and_poll(pdf_path_obj)
    #     下载zip包,并且提取和解析
        md_path = download_and_extract(zip_url, output_dir_obj, pdf_path_obj.stem)
        state["md_path"] = str(md_path)
        state["local_dir"] = str(output_dir_obj)
        with open(state["md_path"], "r", encoding="utf-8") as f:
            state["md_content"] = f.read()
        logger.info(f"md文件生成成功: 解析结果保存在:{md_path}")

    except Exception as e:
        # 必须向上抛出异常：吞掉异常会导致 md_path 为空，
        # 下游 node_md_img 报误导性的"Markdown文件路径不能为空"，真实错误被掩盖
        logger.error(f"节点[{function_name}]: 执行异常:{e}", exc_info=True)
        raise
    finally:
        logger.info(f">>> 结束执行任务节点[{function_name}],state状态为:{state}")
        add_done_task(state["task_id"], function_name)
    return state

if __name__ == "__main__":

    # 单元测试：验证PDF转MD全流程
    logger.info("===== 开始node_pdf_to_md节点单元测试 =====")

    from app.utils.path_util import PROJECT_ROOT
    logger.info(f"测试获取根地址：{PROJECT_ROOT}")

    test_pdf_name = os.path.join("doc", "hak180产品安全手册.pdf")
    test_pdf_path = os.path.join(PROJECT_ROOT, test_pdf_name)

    # 构造测试状态
    test_state = create_default_state(
        task_id="test_pdf2md_task_001",
        pdf_path=test_pdf_path,
        local_dir=os.path.join(PROJECT_ROOT, "output")
    )
    node_pdf_to_md(test_state)
    logger.info("===== 结束node_pdf_to_md节点单元测试 =====")