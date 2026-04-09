"""
Reranker.py - 基于硅基流动 API 的重排序模块
"""

import aiohttp
import asyncio
from typing import List
from logger import logger
from config import Config


class Reranker:
    """重排序器，调用硅基流动 rerank API 对文档进行精排"""

    def __init__(self, api_key: str = None):
        self.api_key = api_key or Config.SILICON_KEY
        self.model = Config.RERANK_MODEL
        self.url = Config.RERANK_API_URL
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

    async def rerank(self, query: str, documents: List[str], top_n: int = None) -> List[str]:
        """
        对文档列表进行重排序，返回排序后的文档列表（按相关性降序）
        :param query: 用户查询
        :param documents: 待重排的文档列表
        :param top_n: 返回前 top_n 个文档，默认使用 Config.TOP_K
        :return: 排序后的文档列表
        """
        if not documents:
            return []

        top_n = top_n or Config.TOP_K
        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": top_n
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(self.url, headers=self.headers, json=payload, timeout=Config.REQUEST_TIMEOUT) as resp:
                    if resp.status == 200:
                        result = await resp.json()
                        # 根据返回格式提取文档列表
                        # 硅基流动返回格式示例：{"results": [{"index": 0, "relevance_score": 0.9, "document": {...}}]}
                        # 这里假设返回的 results 按分数降序排列，我们提取原文
                        if "results" in result:
                            # 如果返回结果中包含 document 原文
                            if "document" in result["results"][0]:
                                sorted_docs = [item["document"]["text"] for item in result["results"]]
                            else:
                                # 否则根据原始索引重新排序原文档列表
                                indices = [item["index"] for item in result["results"]]
                                sorted_docs = [documents[i] for i in indices if i < len(documents)]
                            return sorted_docs[:top_n]
                        else:
                            logger.warning(f"Rerank API 返回格式异常: {result}")
                            return documents[:top_n]
                    else:
                        error_text = await resp.text()
                        logger.error(f"Rerank API 请求失败 (status={resp.status}): {error_text}")
                        return documents[:top_n]  # 降级返回前 top_n 个
        except asyncio.TimeoutError:
            logger.error("Rerank API 请求超时")
            return documents[:top_n]
        except Exception as e:
            logger.error(f"Rerank API 异常: {e}")
            return documents[:top_n]


