"""
VectorStore.py - 向量存储和检索模块

该模块实现了简单的内存向量存储，提供：
1. 向量和文本的存储管理
2. 余弦相似度计算
3. 相似度检索（返回最相关的 top-k 个文本）

这是一个轻量级的向量存储实现，适合小规模数据的原型开发和测试。
对于生产环境的大规模数据，建议使用专业的向量数据库（如 Milvus、Qdrant、ChromaDB 等）。
"""

import math
from typing import List, Tuple, Optional


class VectorItem:
    """
    向量存储项
    
    存储单个文档的向量表示和原始文本。
    每个 VectorItem 代表一个被索引的文档。
    
    Attributes:
        embedding (list): 文档的向量表示（浮点数列表）
        text (str): 原始文本内容
    """
    
    def __init__(self, embedding, text):
        """
        初始化向量存储项
        
        Args:
            embedding (list): 向量表示，如 [0.123, -0.456, 0.789, ...]
            text (str): 原始文本内容
        """
        self.embedding = embedding  # 向量嵌入
        self.text = text            # 原始文本


class VectorStore:
    """
    向量存储类
    
    内存向量存储实现，支持：
    - 添加向量和文本
    - 余弦相似度检索
    - 返回最相似的 top-k 个文本
    
    使用余弦相似度计算向量之间的相似度，值域为 [-1, 1]：
    - 1: 完全相同方向（最相似）
    - 0: 正交（不相关）
    - -1: 完全相反方向（最不相似）
    
    Attributes:
        vectorStore (list): VectorItem 列表，存储所有索引的文档
    """
    
    def __init__(self):
        """
        初始化空向量存储
        """
        # 向量存储列表
        # 每个元素是一个 VectorItem 对象
        self.vectorStore: list[VectorItem] = []
    
    def addEmbedding(self, embedding, text):
        """
        添加向量和文本到存储
        
        Args:
            embedding (list): 文档的向量表示
            text (str): 对应的原始文本
            
        Example:
            store = VectorStore()
            store.addEmbedding([0.1, 0.2, 0.3], "这是第一段文本")
            store.addEmbedding([0.4, 0.5, 0.6], "这是第二段文本")
        """
        # 创建 VectorItem 并添加到列表
        self.vectorStore.append(VectorItem(embedding, text))
    
    def search(self, query_embedding, topk: int = 3):
        """
        检索与查询向量最相似的文本
        
        执行步骤：
        1. 计算查询向量与所有存储向量的余弦相似度
        2. 按相似度降序排序
        3. 返回前 topk 个文本内容
        
        Args:
            query_embedding (list): 查询向量
            topk (int, optional): 返回的结果数量，默认为 3
            
        Returns:
            list: 最相似的文本列表，按相似度从高到低排序
            
        Example:
            results = store.search(query_emb, topk=5)
            # 返回 ["最相关的文本", "第二相关的文本", ...]
        """
        # 步骤1：计算每个存储向量的相似度
        # 使用列表推导式创建 (相似度, 文本) 元组列表
        score_list = []
        for item in self.vectorStore:
            # 计算余弦相似度
            similarity = self.cosSim(query_embedding, item.embedding)
            # 保存相似度和文本
            score_list.append((similarity, item.text))
        
        # 步骤2：按相似度降序排序
        # key=lambda x: x[0] 表示按元组的第一个元素（相似度）排序
        # reverse=True 表示降序（相似度高的在前）
        score_list.sort(key=lambda x: x[0], reverse=True)
        
        # 步骤3：返回前 topk 个文本
        # 只取文本部分，丢弃相似度分数
        return [text for _, text in score_list[:topk]]
    
    def cosSim(self, vec1, vec2):
        """
        计算两个向量的余弦相似度
        
        余弦相似度公式：
            cos(θ) = (A·B) / (||A|| × ||B||)
        
        其中：
            A·B: 点积（对应元素相乘之和）
            ||A||: 向量的模长（欧几里得范数）
        
        余弦相似度的特点：
        - 值域: [-1, 1]
        - 对向量的缩放不敏感
        - 只关心方向，不关心大小
        - 常用于文本相似度计算
        
        Args:
            vec1 (list): 第一个向量
            vec2 (list): 第二个向量
            
        Returns:
            float: 余弦相似度值，范围 [-1, 1]
            
        Example:
            vec1 = [1, 0, 0]
            vec2 = [1, 0, 0]
            similarity = cosSim(vec1, vec2)  # 返回 1.0
            
            vec1 = [1, 0, 0]
            vec2 = [0, 1, 0]
            similarity = cosSim(vec1, vec2)  # 返回 0.0
        """
        # 计算点积：Σ(a_i × b_i)
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        
        # 计算向量1的模长的平方：Σ(a_i²)
        norm_a = sum(a * a for a in vec1)
        
        # 计算向量2的模长的平方：Σ(b_i²)
        norm_b = sum(b * b for b in vec2)
        
        # 处理边界情况：如果任何一个向量为零向量，返回 0
        if norm_a == 0 or norm_b == 0:
            return 0
        
        # 计算余弦相似度
        # 注意：需要取模长的平方根
        return dot_product / (math.sqrt(norm_a) * math.sqrt(norm_b))
    
    def search_with_scores(self, query_embedding, topk: int = 3):
        """
        检索最相似的文本，同时返回相似度分数
        
        与 search() 方法类似，但额外返回相似度分数，
        便于调试和评估检索质量。
        
        Args:
            query_embedding (list): 查询向量
            topk (int, optional): 返回的结果数量，默认为 3
            
        Returns:
            list: 包含 (文本, 相似度) 元组的列表，按相似度降序排序
            
        Example:
            results = store.search_with_scores(query_emb, topk=3)
            for text, score in results:
                print(f"相似度: {score:.4f}, 文本: {text}")
        """
        # 计算所有相似度
        scores = []
        for item in self.vectorStore:
            similarity = self.cosSim(query_embedding, item.embedding)
            scores.append((similarity, item.text))
        
        # 排序并返回 topk
        scores.sort(key=lambda x: x[0], reverse=True)
        return scores[:topk]
    
    def get_all_texts(self):
        """
        获取所有存储的文本
        
        Returns:
            list: 所有文本列表
            
        Example:
            all_texts = store.get_all_texts()
            for text in all_texts:
                print(text)
        """
        return [item.text for item in self.vectorStore]
    
    def get_size(self):
        """
        获取存储的向量数量
        
        Returns:
            int: 存储的文档数量
            
        Example:
            count = store.get_size()
            print(f"已存储 {count} 个文档")
        """
        return len(self.vectorStore)
    
    def clear(self):
        """
        清空所有存储的向量和文本
        
        Example:
            store.clear()  # 重置存储
        """
        self.vectorStore.clear()
    
    def remove_by_index(self, index: int):
        """
        根据索引删除指定的向量项
        
        Args:
            index (int): 要删除的项的索引
            
        Raises:
            IndexError: 如果索引超出范围
            
        Example:
            store.remove_by_index(0)  # 删除第一个文档
        """
        if 0 <= index < len(self.vectorStore):
            del self.vectorStore[index]
        else:
            raise IndexError(f"索引 {index} 超出范围")
    
    def remove_by_text(self, text: str):
        """
        根据文本内容删除向量项
        
        Args:
            text (str): 要删除的文本内容
            
        Returns:
            bool: 是否成功删除
            
        Example:
            success = store.remove_by_text("要删除的文本")
            if success:
                print("删除成功")
        """
        for i, item in enumerate(self.vectorStore):
            if item.text == text:
                del self.vectorStore[i]
                return True
        return False


# 测试代码和示例
if __name__ == '__main__':
    """
    演示向量存储的使用方法
    
    测试内容：
    1. 创建向量存储
    2. 添加文档
    3. 相似度检索
    4. 显示检索结果和分数
    """
    import random
    
    # 创建向量存储实例
    store = VectorStore()
    
    # 模拟文档和向量
    # 在实际使用中，这些向量应该由嵌入模型生成
    documents = [
        "RAG 是检索增强生成技术，可以提高大语言模型的准确性。",
        "向量数据库用于存储和检索向量嵌入。",
        "余弦相似度是计算向量相似度的常用方法。",
        "嵌入模型将文本转换为向量表示。",
        "大型语言模型（LLM）具有强大的文本生成能力。",
        "检索增强生成结合了检索和生成的优势。"
    ]
    
    # 生成模拟向量（实际应该用嵌入模型生成）
    # 这里为了演示，生成随机向量
    # 在实际使用中，应该使用 EmbeddingRetriever 生成真实的向量
    print("=== 添加文档到向量存储 ===")
    for i, doc in enumerate(documents):
        # 生成随机向量（维度为 10）
        # 在实际应用中，向量维度取决于模型（如 768、1024 等）
        random_vector = [random.random() for _ in range(10)]
        store.addEmbedding(random_vector, doc)
        print(f"已添加 {i+1}: {doc[:40]}...")
    
    print(f"\n存储的文档数量: {store.get_size()}")
    
    # 模拟查询向量
    # 在实际使用中，查询向量应该由 EmbeddingRetriever.embedQuery() 生成
    # 这里为了演示，使用与第一个文档相似的向量
    print("\n=== 执行相似度检索 ===")
    
    # 模拟查询：使用第一个文档的向量加上一些噪声
    first_vector = store.vectorStore[0].embedding
    # 创建查询向量（略加修改，模拟相似但不完全相同的查询）
    query_vector = [v + random.uniform(-0.1, 0.1) for v in first_vector]
    
    # 基本检索
    print("\n基本检索（只返回文本）:")
    results = store.search(query_vector, topk=3)
    for i, text in enumerate(results, 1):
        print(f"{i}. {text}")
    
    # 带分数的检索
    print("\n带分数的检索（返回文本和相似度）:")
    results_with_scores = store.search_with_scores(query_vector, topk=3)
    for i, (score, text) in enumerate(results_with_scores, 1):
        print(f"{i}. 相似度: {score:.4f} - {text}")
    
    # 演示其他功能
    print("\n=== 其他功能演示 ===")
    
    # 获取所有文本
    all_texts = store.get_all_texts()
    print(f"所有文本数量: {len(all_texts)}")
    
    # 删除指定文本
    print("\n删除第一个文档...")
    store.remove_by_index(0)
    print(f"删除后剩余文档数: {store.get_size()}")
    
    # 清空存储
    print("\n清空所有存储...")
    store.clear()
    print(f"清空后文档数: {store.get_size()}")
    
    print("\n测试完成！")