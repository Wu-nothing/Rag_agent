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
import json
from pathlib import Path
from config import Config
from logger import logger
from MCPClient import MCPClient
from mcp_servers import MCP_SERVERS
from Agent import Agent
from EmbeddingRetriver import EmbeddingRetriever
from logTitle import logTitle
#from text_splitter import split_daodejing, split_general

# 忽略资源警告
warnings.filterwarnings("ignore", category=ResourceWarning)


class RAGAgent:
    """RAG Agent 管理器（单例模式，支持增量同步）"""
    
    _instance = None
    _agent = None
    _retriever = None
    _mcp_clients = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False  # 添加初始化标志
        return cls._instance
    

    def __init__(self):
        if not getattr(self, '_initialized', False):
            # 其他初始化可以放在这里
            self._initialized = True

    def _create_mcp_clients(self):
        """创建 MCP 客户端（只创建一次）"""
        if self._mcp_clients is None:
            self._mcp_clients = []
            for server in MCP_SERVERS:
                client = MCPClient(
                    name=server["name"],
                    command=server["command"],
                    args=server["args"]
                )
                self._mcp_clients.append(client)
        return self._mcp_clients
    
    async def get_retriever(self):
        """获取检索器（支持增量同步）"""
        if self._retriever is not None:
            logger.info("Using cached retriever, checking for updates...")
            await self._sync_knowledge()
            return self._retriever

        logger.info("Creating new retriever...")
        retriever = EmbeddingRetriever()
        self._retriever = retriever
        await self._sync_knowledge()
        return self._retriever
    
    async def get_agent(self, context: str = ""):
        """获取 Agent（复用实例）"""
        if self._agent is None:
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
        """检索相关上下文，并控制长度（增加相似度过滤）"""
        retriever = await self.get_retriever()
        if retriever.vectorStore.get_size() == 0:
            return ""

        logger.info(f"Retrieving context for: {query[:50]}...")

        candidate_k = Config.TOP_K * Config.CANDIDATE_MULTIPLIER
        results_with_scores = retriever.vectorStore.search_with_scores(query, candidate_k)
        if not results_with_scores:
            return ""

        SIM_THRESHOLD = 0.5
        filtered = [(doc, score, meta) for doc, score, meta in results_with_scores if score >= SIM_THRESHOLD]
        if not filtered:
            logger.info(f"No relevant documents above threshold {SIM_THRESHOLD}")
            return ""

        filtered.sort(key=lambda x: x[1], reverse=True)
        context_list = [doc for doc, _, _ in filtered[:Config.TOP_K]]

        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        MAX_DOC_TOKENS = 2000
        MAX_TOTAL_TOKENS = 28000

        truncated_list = []
        total_tokens = 0
        for doc in context_list:
            tokens = enc.encode(doc)
            if len(tokens) > MAX_DOC_TOKENS:
                doc = enc.decode(tokens[:MAX_DOC_TOKENS]) + "\n...(内容过长已截断)"
                tokens = tokens[:MAX_DOC_TOKENS]
            if total_tokens + len(tokens) + 100 > MAX_TOTAL_TOKENS:
                logger.warning("上下文总 token 接近上限，停止添加更多文档")
                break
            truncated_list.append(doc)
            total_tokens += len(tokens)

        context = "\n\n---\n\n".join(truncated_list)
        logger.info(f"Retrieved {len(truncated_list)} documents, total tokens approx {total_tokens}")
        return context
    
    async def close(self):
        """清理资源"""
        # 安全检查 _initialized 属性
        if not getattr(self, '_initialized', False):
            # 如果没有初始化标志，仍然需要关闭 agent 和 retriever（如果存在）
            if self._agent:
                await self._agent.close()
            if self._retriever:
                await self._retriever.close()
            return
        
        if self._agent:
            await self._agent.close()
        if self._retriever:
            await self._retriever.close()


    
    # ========== 增量同步方法 ==========
    async def _sync_knowledge(self):
        """
        增量同步知识库：检测新增、修改、删除的文件并更新向量库
        """
        if self._retriever is None:
            return
        retriever = self._retriever

        manifest_path = os.path.join(Config.CACHE_DIR, "file_manifest.json")

        # 加载现有清单
        if os.path.exists(manifest_path):
            with open(manifest_path, 'r', encoding='utf-8') as f:
                old_manifest = json.load(f)
        else:
            old_manifest = {}

        # 获取当前 knowledge 目录下的所有支持文件
        from document_loader import is_supported_file
        current_files = {}
        for file in os.listdir(Config.KNOWLEDGE_DIR):
            if not is_supported_file(file):
                continue
            file_path = os.path.join(Config.KNOWLEDGE_DIR, file)
            stat = os.stat(file_path)
            current_files[file] = {
                "mtime": stat.st_mtime,
                "size": stat.st_size
            }

        # 识别变更
        added = []
        modified = []
        deleted = []

        for file, info in current_files.items():
            if file not in old_manifest:
                added.append(file)
            elif (info["mtime"] != old_manifest[file]["mtime"] or
                  info["size"] != old_manifest[file]["size"]):
                modified.append(file)

        for file in old_manifest:
            if file not in current_files:
                deleted.append(file)

        if not added and not modified and not deleted:
            logger.info("No changes detected in knowledge base")
            return

        # 处理删除的文件
        for file in deleted:
            await self._delete_file_from_vectorstore(retriever, file)
            logger.info(f"Deleted file from vector store: {file}")

        # 处理修改的文件（先删除旧数据，再重新添加）
        for file in modified:
            await self._delete_file_from_vectorstore(retriever, file)
            logger.info(f"Modified file, re-indexing: {file}")

        # 处理新增和修改的文件（统一重新索引）
        files_to_index = added + modified
        if files_to_index:
            await self._index_files(retriever, files_to_index)

        # 更新清单
        new_manifest = {file: current_files[file] for file in current_files}
        with open(manifest_path, 'w', encoding='utf-8') as f:
            json.dump(new_manifest, f, indent=2, ensure_ascii=False)

        logger.info(f"Sync completed: added={len(added)}, modified={len(modified)}, deleted={len(deleted)}")

    async def _delete_file_from_vectorstore(self, retriever, filename):
        """从向量库中删除属于某个文件的所有文档"""
        retriever.vectorStore.collection.delete(where={"source": filename})

    async def _index_files(self, retriever, filenames):
        """对指定的文件列表进行索引（切分、添加）"""
        from document_loader import extract_text_from_file
        from text_splitter import split_document

        texts = []
        metadatas = []

        for file in filenames:
            file_path = os.path.join(Config.KNOWLEDGE_DIR, file)
            content = extract_text_from_file(file_path)
            if not content:
                logger.warning(f"Failed to extract text from {file}")
                continue

            chunks = split_document(content, file)
            for chunk_text, meta in chunks:
                texts.append(chunk_text)
                metadatas.append(meta)
            logger.info(f"Split {file} into {len(chunks)} chunks")

        if texts:
            await retriever.embed_documents_batch(texts, metadatas)








#=========================运行代码===========================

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
                # 强制全量重建知识库
                print("🔄 正在重建知识库...")
                manifest_path = os.path.join(Config.CACHE_DIR, "file_manifest.json")
                if os.path.exists(manifest_path):
                    os.remove(manifest_path)
                retriever = await manager.get_retriever()
                retriever.vectorStore.clear()
                await manager._sync_knowledge()   # 重新同步（全量）
                print("✅ 知识库已完全重建")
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
                enhanced_input = f"""【参考信息】
{context}

【用户问题】
{user_input}

【指令】
请优先使用【参考信息】中的内容回答问题。如果【参考信息】与问题无关或不足以给出准确答案，请根据你自己的知识回答。"""
            else:
                enhanced_input = user_input
            # 执行任务（带流式输出）
            print(f"\n💭 思考中... (第 {conversation_count} 轮)\n")
            
            response = await current_agent.invoke(
                enhanced_input,
                stream_callback=None  # 流式输出已在 ChatO penAI 中处理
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
        解决用户的问题。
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

