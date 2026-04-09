"""
logger.py - 统一日志管理
"""

import logging
import sys
from datetime import datetime
from config import Config
import os


def setup_logger(name: str = "RAGAgent", level: int = logging.INFO):
    """配置日志系统"""
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    
    # 文件处理器（修复：使用 os.path.join）
    log_file = os.path.join(Config.CACHE_DIR, f"agent_{datetime.now().strftime('%Y%m%d')}.log")
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    
    # 格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)
    
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
    return logger


# 全局 logger
logger = setup_logger()

