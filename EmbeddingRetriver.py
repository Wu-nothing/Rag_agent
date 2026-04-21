"""
EmbeddingRetriever.py - 嵌入向量检索模块（ChromaDB 版本）
支持父子索引：检索时返回父文档内容，自动去重
"""

from VectorStore import VectorStore
from Reranker import Reranker
from config import Config
import asyncio


class EmbeddingRetriever:
    """嵌入向量检索器（基于 ChromaDB，支持父子索引和重排序）"""
    
    def __init__(self, model=None):
        self.embeddingModel = model  # 保留参数，ChromaDB 内部处理
        self.vectorStore = VectorStore()
        self.reranker = Reranker() if Config.RERANK_ENABLED else None
    
    async def embedDocument(self, text: str, metadata: dict = None):
        """添加文档（自动向量化）"""
        return self.vectorStore.add_embedding(text, metadata)
    
    async def embed_documents_batch(self, texts: list, metadatas: list = None, ids: list = None):
        """批量添加文档（自动向量化）"""
        if not texts:
            return []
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
        检索相关文档，返回父文档内容（去重后）
        流程：向量检索候选 → 去重（按 parent_id）→ 排序 → 重排序（可选）
        """
        if topk is None:
            topk = Config.TOP_K

        candidate_k = topk * Config.CANDIDATE_MULTIPLIER
        results = self.vectorStore.search_with_scores(query, candidate_k)
        if not results:
            return []

        # 按 parent_id 去重，保留最高分
        parent_map = self._deduplicate_by_parent(results)

        # 按分数降序排序，取前 topk 个父文档内容
        sorted_parents = sorted(parent_map.items(), key=lambda x: x[1][1], reverse=True)
        final_docs = [content for _, (content, _) in sorted_parents[:topk]]

        # 如果启用重排序且文档数大于1，进行重排
        if self.reranker and len(final_docs) > 1:
            final_docs = await self.reranker.rerank(query, final_docs, top_n=topk)

        return final_docs

    def _deduplicate_by_parent(self, results):
        """
        输入: results 为 search_with_scores 返回的 [(doc, score, metadata), ...]
        输出: dict {parent_id: (parent_content, max_score)}
        """
        parent_map = {}
        for doc, score, meta in results:
            parent_id = meta.get('parent_id', meta.get('source', doc))
            parent_content = meta.get('parent_content', doc)
            if parent_id not in parent_map or score > parent_map[parent_id][1]:
                parent_map[parent_id] = (parent_content, score)
        return parent_map
    
    async def retrive_with_scores(self, query: str, topk: int = 3):
        """检索并返回分数（原始子片段，不推荐直接使用，保留用于调试）"""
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