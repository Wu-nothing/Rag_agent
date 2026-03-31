"""
main.py - RAG Agent 主入口（ChromaDB 版本）
特性：
- ✅ ChromaDB 持久化存储，自动保存向量数据
- ✅ Agent 复用，支持多轮对话
- ✅ 流式输出，实时显示响应
- ✅ 会话历史持久化
- ✅ 完善的错误处理和日志
"""

import asyncio
import os
import sys
import warnings
from pathlib import Path

from config import Config
from logger import logger
from MCPClient import MCPClient
from Agent import Agent
from EmbeddingRetriver import EmbeddingRetriever
from logTitle import logTitle

# 忽略资源警告
warnings.filterwarnings("ignore", category=ResourceWarning)


class RAGAgent:
    """RAG Agent 管理器（单例模式）"""
    
    _instance = None
    _agent = None
    _retriever = None
    _mcp_clients = None  # 缓存 MCP 客户端
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def _create_mcp_clients(self):
        """创建 MCP 客户端（只创建一次）"""
        if self._mcp_clients is None:
            self._mcp_clients = []
            for server_config in Config.MCP_SERVERS:
                client = MCPClient(
                    name=server_config["name"],
                    command=server_config["command"],
                    args=server_config["args"]
                )
                self._mcp_clients.append(client)
        return self._mcp_clients
    
    async def get_retriever(self):
        """获取检索器（ChromaDB 自动持久化）"""
        if self._retriever is not None:
            logger.info("Using cached retriever")
            return self._retriever
        
        logger.info("Creating new retriever...")
        retriever = EmbeddingRetriever()
        
        # 检查是否已有数据（ChromaDB 自动持久化）
        if retriever.vectorStore.get_size() > 0:
            logger.info(f"Loaded existing ChromaDB data with {retriever.vectorStore.get_size()} documents")
            self._retriever = retriever
            return self._retriever
        
        # 首次运行，索引文档
        if not os.path.exists(Config.KNOWLEDGE_DIR):
            logger.warning(f"Knowledge directory not found: {Config.KNOWLEDGE_DIR}")
            self._retriever = retriever
            return self._retriever
        
        # 索引文档
        logger.info(f"Indexing documents from {Config.KNOWLEDGE_DIR}...")
        file_count = 0
        
        for file in os.listdir(Config.KNOWLEDGE_DIR):
            if file.endswith(('.txt', '.md', '.rst', '.json')):
                file_path = os.path.join(Config.KNOWLEDGE_DIR, file)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read()
                    if text.strip():
                        await retriever.embedDocument(text)
                        file_count += 1
                        logger.debug(f"Indexed: {file}")
                except Exception as e:
                    logger.error(f"Error reading {file}: {e}")
        
        logger.info(f"Indexed {file_count} documents")
        self._retriever = retriever
        return self._retriever
    
    async def get_agent(self, context: str = ""):
        """获取 Agent（复用实例）"""
        if self._agent is None:
            # 只在第一次创建 Agent 时创建 MCP 客户端
            mcp_clients = self._create_mcp_clients()
            
            self._agent = Agent(
                model=Config.LLM_MODEL,
                mcpClients=mcp_clients,
                context=context
            )
            await self._agent.init()
            logger.info("Agent initialized")
        
        return self._agent
    
    async def retrieve_context(self, query: str):
        """检索相关上下文"""
        retriever = await self.get_retriever()
        
        if retriever.vectorStore.get_size() == 0:
            return ""
        
        logger.info(f"Retrieving context for: {query[:50]}...")
        context_list = await retriever.retrive(query, Config.TOP_K)
        context = "\n\n---\n\n".join(context_list)
        logger.info(f"Retrieved {len(context_list)} documents")
        
        return context
    
    async def close(self):
        """清理资源"""
        if self._agent:
            await self._agent.close()
        if self._retriever:
            await self._retriever.close()


async def interactive_mode():
    """多轮交互模式"""
    
    print("\n" + "="*70)
    print("🤖 RAG Agent 多轮交互模式（ChromaDB 版本）")
    print("="*70)
    print("✨ 特性：")
    print("   • ChromaDB 持久化 - 向量数据自动保存")
    print("   • 流式输出 - 实时显示响应")
    print("   • 会话持久 - 历史可保存/恢复")
    print("   • 高性能 - Agent 复用，响应快速")
    print("="*70)
    print("📝 命令：")
    print("   /quit, /exit, /q  - 退出程序")
    print("   /clear            - 清空对话历史")
    print("   /reload           - 重新加载文档")
    print("   /save             - 保存当前会话")
    print("   /load             - 加载上次会话")
    print("   /help             - 显示帮助")
    print("="*70 + "\n")
    
    manager = RAGAgent()
    current_agent = None
    conversation_count = 0
    
    try:
        # 预加载检索器
        print("⏳ 初始化系统...")
        retriever = await manager.get_retriever()
        doc_count = retriever.vectorStore.get_size()
        print(f"✅ 系统就绪，已加载 {doc_count} 个文档\n")
        
        while True:
            user_input = input("📝 你: ").strip()
            
            if not user_input:
                continue
            
            # 处理命令
            if user_input.lower() in ['/quit', '/exit', '/q']:
                print("\n👋 再见！")
                break
            
            if user_input.lower() == '/clear':
                if current_agent and current_agent.llm:
                    current_agent.llm.clear_history()
                    print("✅ 对话历史已清空")
                continue
            
            if user_input.lower() == '/reload':
                # 清空 ChromaDB 数据
                retriever.vectorStore.clear()
                # 重新索引
                print("🔄 重新加载文档...")
                knowledgeDir = Config.KNOWLEDGE_DIR
                if os.path.exists(knowledgeDir):
                    for file in os.listdir(knowledgeDir):
                        if file.endswith(('.txt', '.md', '.rst', '.json')):
                            file_path = os.path.join(knowledgeDir, file)
                            try:
                                with open(file_path, 'r', encoding='utf-8') as f:
                                    text = f.read()
                                if text.strip():
                                    await retriever.embedDocument(text)
                            except Exception as e:
                                print(f"Error reading {file}: {e}")
                print("✅ 文档已重新加载")
                continue
            
            if user_input.lower() == '/save':
                if current_agent and current_agent.llm:
                    current_agent.llm.save_history(Config.HISTORY_FILE)
                    print(f"✅ 会话已保存到 {Config.HISTORY_FILE}")
                continue
            
            if user_input.lower() == '/load':
                if current_agent and current_agent.llm:
                    if current_agent.llm.load_history(Config.HISTORY_FILE):
                        print(f"✅ 会话已从 {Config.HISTORY_FILE} 加载")
                    else:
                        print("❌ 加载失败")
                continue
            
            if user_input.lower() == '/help':
                print("\n命令列表：")
                print("  /quit, /exit, /q  - 退出程序")
                print("  /clear            - 清空对话历史")
                print("  /reload           - 重新加载文档")
                print("  /save             - 保存当前会话")
                print("  /load             - 加载上次会话")
                print()
                continue
            
            conversation_count += 1
            
            # 检索相关上下文
            print("🔍 检索相关知识...", end="", flush=True)
            context = await manager.retrieve_context(user_input)
            print(" ✓")
            
            # 获取或创建 Agent
            current_agent = await manager.get_agent(context)
            
            # 构建增强提示
            enhanced_input = user_input
            if context:
                enhanced_input = f"【参考信息】\n{context}\n\n【用户问题】\n{user_input}"
            
            # 执行任务（带流式输出）
            print(f"\n💭 思考中... (第 {conversation_count} 轮)\n")
            
            response = await current_agent.invoke(
                enhanced_input,
                stream_callback=None  # 流式输出已在 ChatOpenAI 中处理
            )
            
            print()  # 额外换行
            
    finally:
        await manager.close()


async def single_mode():
    """单次执行模式"""
    
    print("\n🚀 单次执行模式\n")
    
    manager = RAGAgent()
    
    try:
        # 预设任务
        TASK = f"""
        告诉我 Chelsey Dietrich 的信息，从 knowledge 目录中查找，
        总结后创作一个关于她的故事，保存到{Config.CURRENT_DIR}/antonette.md
        """
        
        print(f"📋 任务: {TASK[:100]}...\n")
        
        # 检索上下文
        print("🔍 检索上下文...")
        context = await manager.retrieve_context(TASK)
        
        if context:
            logTitle("Retrieved Context")
            print(context)
        
        # 获取 Agent
        print("\n🤖 初始化 Agent...")
        agent = await manager.get_agent(context)
        
        # 执行任务
        print("\n⚙️ 执行任务中...\n")
        response = await agent.invoke(TASK)
        
        print("\n" + "="*50)
        print("📄 执行结果:")
        print("="*50)
        print(response)
        print("="*50)
        
    finally:
        await manager.close()


# ========== 程序入口 ==========
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG Agent System (ChromaDB Version)")
    parser.add_argument(
        "--mode", "-m",
        choices=["interactive", "single"],
        default="interactive",
        help="运行模式: interactive(交互式) 或 single(单次执行)"
    )
    
    args = parser.parse_args()
    
    try:
        if args.mode == "interactive":
            asyncio.run(interactive_mode())
        else:
            asyncio.run(single_mode())
            
    except KeyboardInterrupt:
        print("\n\n⚠️ 程序被用户中断")
    except Exception as e:
        logger.error(f"程序错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\n🏁 程序结束")