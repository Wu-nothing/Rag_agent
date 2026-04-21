"""
config.py - 统一配置管理
"""

import os
import dotenv

dotenv.load_dotenv()


class Config:
    """全局配置类"""
    
    # 模型配置
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")  #也可以用 “BAAI/bge-large-zh-v1.5”这个embedding模型
    LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-ai/DeepSeek-V3")
    
    # API 配置
    API_KEY = os.getenv("API_KEY", "")
    BASE_URL = os.getenv("BASE_URL", "")
    SILICON_KEY = os.getenv("SILICON_KEY", "")  # 用于嵌入 API
    
    # 路径配置
    CURRENT_DIR = os.getcwd()
    KNOWLEDGE_DIR = os.path.join(CURRENT_DIR, "knowledge")
    CACHE_DIR = os.path.join(CURRENT_DIR, ".cache")
    CACHE_FILE = os.path.join(CACHE_DIR, "knowledge_cache.pkl")
    HISTORY_FILE = os.path.join(CACHE_DIR, "conversation_history.json")
    
    # RAG 配置
    TOP_K = 2        # 最终返回的文档数
    CANDIDATE_MULTIPLIER = 2     # 向量检索候选倍数（例如 TOP_K * 2 = 6 个候选）
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50


    # 重排序配置
    RERANK_ENABLED = True        # 是否启用重排序
    RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3" )  # 硅基流动重排序模型
    RERANK_API_URL = os.getenv("RERANK_API_URL", "https://api.siliconflow.cn/v1/rerank" )  # 重排序 API 端点
    
    # ========== 自动摘要配置 ==========
    ENABLE_AUTO_SUMMARY = True          # 是否启用自动摘要
    SUMMARY_THRESHOLD = 20              # 消息条数超过此值触发摘要（不含系统消息）
    SUMMARY_KEEP_RECENT = 6             # 摘要后保留最近的消息条数
    SUMMARY_MODEL = os.getenv("LLM_MODEL", "")   # 摘要使用的模型（可使用相同模型）
    SUMMARY_MAX_TOKENS = 500            # 摘要最大 token 数
    SUMMARY_TEMPERATURE = 0.5           # 摘要生成的温度


    
    # 性能配置
    REQUEST_TIMEOUT = 30
    MAX_RETRIES = 3
    RETRY_DELAY = 1
    
    @classmethod
    def ensure_directories(cls):
        """确保必要的目录存在"""
        os.makedirs(cls.CACHE_DIR, exist_ok=True)
        os.makedirs(cls.KNOWLEDGE_DIR, exist_ok=True)


# 初始化目录
Config.ensure_directories()

