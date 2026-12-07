from FlagEmbedding import FlagReranker
from app.conf.reranker_config import reranker_config
import threading

_reranker_model = None
# 加载锁：防止 LangGraph 并行节点同时首次加载重排序模型引发 torch 竞态（meta tensor 类异常）
_reranker_model_lock = threading.Lock()

def get_reranker_model():
    global _reranker_model
    if _reranker_model is None:
        with _reranker_model_lock:
            if _reranker_model is None:
                _reranker_model = FlagReranker(
                    model_name_or_path=reranker_config.bge_reranker_large,
                    device=reranker_config.bge_reranker_device,
                    use_fp16=reranker_config.bge_reranker_fp16
                )
    return _reranker_model