"""
EmbeddingRetriever.py - 嵌入向量检索模块（ChromaDB 版本）
"""

from VectorStore import VectorStore


class EmbeddingRetriever:
    """嵌入向量检索器（基于 ChromaDB）"""
    
    def __init__(self, model=None):
        self.embeddingModel = model  # 保留参数，ChromaDB 内部处理
        self.vectorStore = VectorStore()
    
    async def embedDocument(self, text: str, metadata: dict = None):
        """添加文档（自动向量化）"""
        return self.vectorStore.add_embedding(text, metadata)
    
    async def embed(self, text: str):
        """向量化（ChromaDB 内部处理）"""
        return None
    
    async def retrive(self, query: str, topk: int = 3):
        """检索相关文档"""
        return self.vectorStore.search(query, topk)
    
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