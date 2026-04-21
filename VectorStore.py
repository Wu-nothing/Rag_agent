"""
VectorStore.py - ChromaDB 向量存储（使用 API 嵌入）
"""

import os
import chromadb
from chromadb.utils import embedding_functions
from config import Config


class VectorStore:
    """基于 ChromaDB 的向量存储（使用 API 嵌入）"""
    
    def __init__(self, collection_name: str = "rag_documents"):
        # 持久化目录
        self.persist_dir = os.path.join(Config.CACHE_DIR, "chromadb")
        os.makedirs(self.persist_dir, exist_ok=True)
        
        # 创建 ChromaDB 客户端（持久化到磁盘）
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        
        # 使用硅基流动 API 进行嵌入（不下载模型）
        self.embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
            api_key=Config.SILICON_KEY,
            model_name=Config.EMBEDDING_MODEL,  # 如 "BAAI/bge-large-zh-v1.5"
            api_base="https://api.siliconflow.cn/v1"
        )
        
        # 获取或创建集合
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_embedding(self, text: str, metadata: dict = None, doc_id: str = None):
        """添加单个文档（自动向量化）"""
        import uuid
        if doc_id is None:
            doc_id = str(uuid.uuid4())
        
        self.collection.add(
            documents=[text],
            metadatas=[metadata] if metadata else None,
            ids=[doc_id]
        )
        return doc_id
    
    def add_embeddings(self, texts: list, metadatas: list = None, ids: list = None):
        """批量添加文档（自动分批，每批最多 64 个）"""
        if not texts:
            return []

        batch_size = 64  # 嵌入 API 限制
        total = len(texts)

        if ids is None:
            import uuid
            ids = [str(uuid.uuid4()) for _ in texts]

        # 分批处理
        for i in range(0, total, batch_size):
            batch_texts = texts[i:i+batch_size]
            batch_ids = ids[i:i+batch_size]
            batch_metadatas = metadatas[i:i+batch_size] if metadatas else None

            self.collection.add(
                documents=batch_texts,
                metadatas=batch_metadatas,
                ids=batch_ids
            )

        return ids
    
    def search(self, query: str, topk: int = 3):
        """检索相似文档"""
        results = self.collection.query(
            query_texts=[query],
            n_results=topk
        )
        
        if results['documents'] and results['documents'][0]:
            return results['documents'][0]
        return []
    
    def search_with_scores(self, query: str, topk: int = 3):
        """检索并返回相似度分数"""
        results = self.collection.query(
            query_texts=[query],
            n_results=topk,
            include=["documents", "distances", "metadatas"]
        )
        
        if results['documents'] and results['documents'][0]:
            items = []
            for i, doc in enumerate(results['documents'][0]):
                score = 1 - results['distances'][0][i]  # 距离转相似度
                metadata = results['metadatas'][0][i] if results['metadatas'] else None
                items.append((doc, score, metadata))
            return items
        return []
    
    def get_size(self):
        """获取文档数量"""
        return self.collection.count()
    
    def clear(self):
        """清空集合"""
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.create_collection(
            name=self.collection.name,
            embedding_function=self.embedding_fn
        )
    
    def delete(self, ids: list):
        """删除指定文档"""
        self.collection.delete(ids=ids)
    
    def get_all(self):
        """获取所有文档"""
        results = self.collection.get()
        return results['documents'] if results['documents'] else []


