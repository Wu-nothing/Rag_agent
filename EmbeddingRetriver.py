"""
EmbeddingRetriever.py - 嵌入向量检索模块（ChromaDB 版本）
"""

from VectorStore import VectorStore
from Reranker import Reranker
from config import Config
import asyncio



class EmbeddingRetriever:
    """嵌入向量检索器（基于 ChromaDB）"""
    
    def __init__(self, model=None):
        self.embeddingModel = model  # 保留参数，ChromaDB 内部处理
        self.vectorStore = VectorStore()
        self.reranker = Reranker() if Config.RERANK_ENABLED else None
    
    async def embedDocument(self, text: str, metadata: dict = None):
        """添加文档（自动向量化）"""
        return self.vectorStore.add_embedding(text, metadata)
    
    # ---------- 新增批量方法 ----------
    async def embed_documents_batch(self, texts: list, metadatas: list = None, ids: list = None):
        """
        批量添加文档（自动向量化）
        :param texts: 文档内容列表
        :param metadatas: 元数据列表（可选，长度需与 texts 一致）
        :param ids: 文档 ID 列表（可选，自动生成 UUID）
        :return: 文档 ID 列表
        """
        if not texts:
            return []
        # 将同步的 ChromaDB 批量添加操作放到线程池执行，避免阻塞事件循环
        return await asyncio.to_thread(
            self.vectorStore.add_embeddings,
            texts,
            metadatas,
            ids
        )
    async def embed(self, text: str):
        """向量化（ChromaDB 内部处理）"""
        return None
    
    async def retrive(self, query: str, topk: int = None):
        """
        检索相关文档，若启用重排序则先获取候选再重排
        """
        if topk is None:
            topk = Config.TOP_K

        # 1. 向量检索获取候选（数量为 topk * 候选倍数）
        candidate_k = topk * Config.CANDIDATE_MULTIPLIER
        candidates = self.vectorStore.search(query, candidate_k)

        if not candidates:
            return []

        # 2. 如果启用重排序且候选数量大于最终需要数量，进行重排
        if self.reranker and len(candidates) > topk:
            reranked = await self.reranker.rerank(query, candidates, top_n=topk)
            return reranked
        else:
            # 否则直接返回前 topk 个
            return candidates[:topk]
    
    async def retrive_with_scores(self, query: str, topk: int = 3):
        """检索并返回分数"""
        return self.vectorStore.search_with_scores(query, topk)
    
    def save_cache(self, filepath: str):
        """ChromaDB 自动持久化，无需额外保存"""
        pass
    
    def load_cache(self, filepath: str):
        """ChromaDB 自动加载"""
        return True
    
    async def close(self):
        """关闭连接（ChromaDB 无需关闭）"""
        pass



