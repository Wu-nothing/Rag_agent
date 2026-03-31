"""
config.py - 统一配置管理
"""

import os
import dotenv

dotenv.load_dotenv()


class Config:
    """全局配置类"""
    
    # 模型配置
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5")
    LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
    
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
    TOP_K = 3
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    
    # MCP 服务器配置（支持多个）
    MCP_SERVERS = [
        {
            "name": "fetch",
            "command": "uvx",
            "args": ['mcp-server-fetch']
        },
        {
            "name": "file",
            "command": "npx",
            "args": ['-y', '@modelcontextprotocol/server-filesystem', CURRENT_DIR]
        }
    ]
    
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