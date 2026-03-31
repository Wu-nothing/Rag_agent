"""
EmbeddingRetriever.py - 嵌入向量检索模块

该模块实现了 RAG (Retrieval-Augmented Generation) 的核心功能：
1. 将文档转换为向量嵌入
2. 存储向量和原始文本
3. 根据查询检索最相关的文档

使用硅基流动（SiliconFlow）的嵌入模型 API 进行向量化。
支持中文文本，使用 BAAI/bge-large-zh-v1.5 等中文优化模型。
"""

import requests
import os
import dotenv
import json
from VectorStore import VectorStore

# 加载环境变量
dotenv.load_dotenv()


class EmbeddingRetriever:
    """
    嵌入向量检索器
    
    提供文档向量化、存储和检索功能。
    使用外部 API 进行文本嵌入，使用内存向量存储进行相似度检索。
    
    Attributes:
        embeddingModel (str): 嵌入模型名称，如 "BAAI/bge-large-zh-v1.5"
        vectorStore (VectorStore): 向量存储实例，管理向量和文本
        key (str): API 密钥（从环境变量获取）
    
    Example:
        retriever = EmbeddingRetriever("BAAI/bge-large-zh-v1.5")
        await retriever.embedDocument("这是一段文本")
        results = await retriever.retrive("查询文本", topk=3)
    """
    
    def __init__(self, model):
        """
        初始化嵌入检索器
        
        Args:
            model (str): 嵌入模型名称
                推荐模型：
                - "BAAI/bge-large-zh-v1.5": 中文优化，效果较好
                - "BAAI/bge-base-zh-v1.5": 中文优化，速度较快
                - "text-embedding-ada-002": OpenAI 模型（需要 OpenAI API）
        """
        # 保存嵌入模型名称
        self.embeddingModel = model
        
        # 创建向量存储实例
        # VectorStore 负责管理向量和文本的存储和检索
        self.vectorStore = VectorStore()
        
        # 从环境变量获取 API 密钥
        # 使用硅基流动（SiliconFlow）的 API Key
        self.key = os.getenv("SILICON_KEY")
        
        # 可选：打印 API 密钥状态（调试用）
        # if not self.key:
        #     print("Warning: SILICON_KEY not found in environment variables")
    
    async def embedDocument(self, text):
        """
        将文档文本向量化并存储
        
        这是 RAG 流程中的索引阶段：
        1. 调用嵌入 API 将文本转换为向量
        2. 将向量和原始文本存入向量存储
        
        Args:
            text (str): 要向量化的文档文本
            
        Returns:
            list: 文档的向量表示（浮点数列表）
            
        Example:
            emb = await retriever.embedDocument("这是一段需要检索的文档")
        """
        # 调用嵌入 API 获取向量
        doc_emb = await self.embed(text)
        
        # 将向量和原始文本添加到向量存储
        # VectorStore 会保存向量用于后续的相似度计算
        self.vectorStore.addEmbedding(doc_emb, text)
        
        return doc_emb
    
    async def embedQuery(self, text):
        """
        将查询文本向量化（不存储）
        
        与 embedDocument 的区别：
        - embedDocument: 存储向量（用于索引）
        - embedQuery: 只返回向量（用于检索）
        
        Args:
            text (str): 查询文本
            
        Returns:
            list: 查询的向量表示
            
        Example:
            query_emb = await retriever.embedQuery("用户的问题")
        """
        return await self.embed(text)
    
    async def embed(self, text):
        """
        核心嵌入方法：调用 API 将文本转换为向量
        
        使用硅基流动（SiliconFlow）的嵌入 API。
        API 地址：https://api.siliconflow.cn/v1/embeddings
        
        Args:
            text (str): 要向量化的文本
            
        Returns:
            list: 向量表示，如 [0.123, -0.456, 0.789, ...]
            
        Raises:
            Exception: 如果 API 调用失败或返回错误
            
        Note:
            向量维度取决于模型：
            - BAAI/bge-large-zh-v1.5: 1024 维
            - BAAI/bge-base-zh-v1.5: 768 维
            - text-embedding-ada-002: 1536 维
        """
        # 硅基流动嵌入 API 地址
        url = "https://api.siliconflow.cn/v1/embeddings"
        
        # 构建请求体
        # encoding_format 指定返回格式：float 或 base64
        payload = {
            "model": self.embeddingModel,        # 嵌入模型名称
            "input": text,                       # 要向量化的文本
            "encoding_format": "float"           # 返回浮点数数组
        }
        
        # 构建请求头
        headers = {
            "Authorization": f"Bearer {self.key}",  # API 认证
            "Content-Type": "application/json"      # JSON 格式
        }
        
        # 发送 POST 请求
        # 使用 requests 库进行同步请求（在异步函数中运行）
        # 注意：这里使用同步请求，可能会阻塞事件循环
        # 生产环境建议使用 aiohttp 等异步库
        response = requests.request("POST", url, json=payload, headers=headers)
        
        # 解析响应
        data = response.json()
        
        # 提取向量数据
        # API 返回格式：
        # {
        #     "data": [
        #         {"embedding": [0.1, 0.2, ...], "index": 0}
        #     ],
        #     "model": "BAAI/bge-large-zh-v1.5",
        #     ...
        # }
        return data["data"][0]['embedding']
    
    async def retrive(self, query: str, topk: int = 3):
        """
        检索与查询最相关的文档
        
        RAG 流程中的检索阶段：
        1. 将查询文本向量化
        2. 在向量存储中搜索最相似的文档
        3. 返回 top-k 个最相关的文档内容
        
        Args:
            query (str): 查询文本
            topk (int, optional): 返回的文档数量，默认为 3
            
        Returns:
            list: 检索到的文档文本列表，按相似度降序排列
            
        Example:
            results = await retriever.retrive("如何实现 RAG？", topk=5)
            # 返回 ["文档1", "文档2", ...]
        """
        # 步骤1：将查询向量化
        query_emb = await self.embedQuery(query)
        
        # 步骤2：在向量存储中搜索
        # search 方法会计算余弦相似度并返回最相似的 topk 个文档
        return self.vectorStore.search(query_emb, topk)


# 测试代码
async def main():
    """
    测试嵌入检索器的功能
    
    演示如何使用 EmbeddingRetriever 进行文档索引和检索
    """
    # 使用中文优化模型
    model = "BAAI/bge-large-zh-v1.5"
    embed = EmbeddingRetriever(model=model)
    
    # 测试1：单个文本嵌入
    print("=== 测试文本嵌入 ===")
    text = "你好，这是一段测试文本"
    embedding = await embed.embed(text)
    print(f"文本: {text}")
    print(f"向量维度: {len(embedding)}")
    print(f"向量前5个值: {embedding[:5]}")
    print()
    
    # 测试2：文档索引和检索
    print("=== 测试文档索引和检索 ===")
    
    # 添加文档
    documents = [
        "RAG 是检索增强生成技术，可以提高大语言模型的准确性。",
        "向量数据库用于存储和检索向量嵌入。",
        "余弦相似度是计算向量相似度的常用方法。",
        "嵌入模型将文本转换为向量表示。"
    ]
    
    for doc in documents:
        await embed.embedDocument(doc)
        print(f"已索引: {doc[:30]}...")
    
    print()
    
    # 检索查询
    query = "如何提高大语言模型准确性？"
    results = await embed.retrive(query, topk=2)
    
    print(f"查询: {query}")
    print("检索结果:")
    for i, result in enumerate(results, 1):
        print(f"{i}. {result}")
    
    return embedding


if __name__ == '__main__':
    import asyncio
    
    # 运行测试
    # 注意：需要先设置环境变量 SILICON_KEY
    try:
        result = asyncio.run(main())
        print("\n测试完成！")
    except Exception as e:
        print(f"测试失败: {e}")
        print("请确保已设置环境变量 SILICON_KEY")