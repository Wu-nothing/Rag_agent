import asyncio
import os
import logging
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from config import Config
from MCPClient import MCPClient
from Agent import Agent
from EmbeddingRetriver import EmbeddingRetriever

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="RAG Agent Web UI")

# 添加 CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局实例
_agent: Agent = None
_retriever: EmbeddingRetriever = None

# HTML 文件路径
HTML_FILE = os.path.join(os.path.dirname(__file__), "templates", "index.html")
logger.info(f"HTML 文件路径: {HTML_FILE}")
logger.info(f"HTML 文件是否存在: {os.path.exists(HTML_FILE)}")

class ChatRequest(BaseModel):
    message: str

class RAGManager:
    async def get_retriever(self):
        global _retriever
        if _retriever is None:
            _retriever = EmbeddingRetriever()
            if _retriever.vectorStore.get_size() == 0 and os.path.exists(Config.KNOWLEDGE_DIR):
                await self._index_documents()
        return _retriever

    async def _index_documents(self):
        retriever = await self.get_retriever()
        for file in os.listdir(Config.KNOWLEDGE_DIR):
            if file.endswith(('.txt', '.md', '.rst', '.json')):
                file_path = os.path.join(Config.KNOWLEDGE_DIR, file)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read()
                    if text.strip():
                        await retriever.embedDocument(text)
                except Exception as e:
                    logger.error(f"索引文件 {file} 失败: {e}")

    async def get_agent(self, context: str = ""):
        global _agent
        if _agent is None:
            mcp_clients = []
            for server_config in Config.MCP_SERVERS:
                client = MCPClient(
                    name=server_config["name"],
                    command=server_config["command"],
                    args=server_config["args"]
                )
                mcp_clients.append(client)

            _agent = Agent(
                model=Config.LLM_MODEL,
                mcpClients=mcp_clients,
                sysprompt="你是一个友好的 AI 助手。",
                context=context
            )
            await _agent.init()
            logger.info("Agent 初始化完成")
        return _agent

    async def retrieve_context(self, query: str):
        retriever = await self.get_retriever()
        if retriever.vectorStore.get_size() == 0:
            return ""
        docs = await retriever.retrive(query, topk=Config.TOP_K)
        return "\n\n---\n\n".join(docs) if docs else ""

rag_manager = RAGManager()

@app.get("/")
async def get():
    """直接返回 HTML 文件"""
    try:
        if os.path.exists(HTML_FILE):
            with open(HTML_FILE, 'r', encoding='utf-8') as f:
                html_content = f.read()
            
            # 调试：检查 HTML 内容
            logger.info(f"HTML 文件大小: {len(html_content)} 字符")
            
            # 检查是否是有效的 HTML
            if '<!DOCTYPE html>' in html_content and '<html' in html_content:
                logger.info("HTML 文件格式正确")
                return HTMLResponse(content=html_content, media_type="text/html")
            else:
                logger.error("HTML 文件格式错误")
                return HTMLResponse(
                    content="<h1>HTML 文件格式错误，请检查 templates/index.html 文件</h1>", 
                    status_code=500,
                    media_type="text/html"
                )
        else:
            logger.error(f"HTML 文件不存在: {HTML_FILE}")
            return HTMLResponse(
                content=f"<h1>文件不存在: {HTML_FILE}</h1><p>请创建 templates/index.html 文件</p>", 
                status_code=404,
                media_type="text/html"
            )
    except Exception as e:
        logger.error(f"读取 HTML 文件失败: {e}")
        return HTMLResponse(
            content=f"<h1>错误: {str(e)}</h1>", 
            status_code=500,
            media_type="text/html"
        )

@app.get("/test")
async def test():
    """测试端点"""
    return {"status": "ok", "message": "服务器正常运行"}

@app.get("/test-stream")
async def test_stream():
    """测试流式响应"""
    async def generate():
        for i in range(10):
            yield f"测试数据 {i}\n"
            await asyncio.sleep(0.2)
    
    return StreamingResponse(generate(), media_type="text/plain")

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    user_input = request.message.strip()
    if not user_input:
        return StreamingResponse(iter([""]), media_type="text/plain")

    logger.info(f"===== 开始处理请求 =====")
    logger.info(f"用户输入: {user_input}")

    try:
        # 检索上下文
        logger.info("开始检索上下文...")
        context = await rag_manager.retrieve_context(user_input)
        logger.info(f"检索到 {len(context)} 字符的上下文")
        
        agent = await rag_manager.get_agent(context)

        enhanced_input = user_input
        if context:
            enhanced_input = f"【参考信息】\n{context}\n\n【用户问题】\n{user_input}"
        
        logger.info(f"增强后的输入长度: {len(enhanced_input)}")
        
        async def generate():
            logger.info("流式生成器启动")
            queue = asyncio.Queue()
            token_count = 0
            
            async def stream_callback(token: str):
                nonlocal token_count
                token_count += 1
                logger.info(f"✅ 收到 token #{token_count}: '{token[:50]}'")
                await queue.put(token)

            logger.info("启动 Agent 任务...")
            
            try:
                # 直接启动 Agent 任务，不放测试数据
                task = asyncio.create_task(
                    agent.invoke(prompt=enhanced_input, stream_callback=stream_callback)
                )
                logger.info("Agent 任务已启动")
                
                # 消费队列
                while True:
                    try:
                        # 直接获取，不设超时，避免调度问题
                        token = await queue.get()
                        logger.debug(f"发送 token: '{token[:50]}'")
                        yield token
                    except Exception as e:
                        logger.error(f"流式输出异常: {e}", exc_info=True)
                        yield f"\n❌ 错误: {str(e)}"
                        break
                    
                    # 检查任务是否完成且队列为空
                    if task.done() and queue.empty():
                        # 检查异常
                        if task.exception():
                            error_msg = str(task.exception())
                            logger.error(f"任务异常: {error_msg}")
                            yield f"\n❌ 错误: {error_msg}"
                        break
                
                await task
                logger.info(f"流式输出完成，共发送 {token_count} 个 token")
                
            except Exception as e:
                logger.error(f"Agent 执行异常: {e}", exc_info=True)
                yield f"\n❌ Agent 错误: {str(e)}"

        logger.info("返回 StreamingResponse")
        return StreamingResponse(
            generate(), 
            media_type="text/plain; charset=utf-8",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            }
        )
        
    except Exception as e:
        logger.error(f"请求异常: {e}", exc_info=True)
        error_msg = f"❌ 错误: {str(e)}"
        return StreamingResponse(iter([error_msg]), media_type="text/plain")

@app.on_event("startup")
async def startup_event():
    try:
        logger.info("正在启动 Web UI...")
        await rag_manager.get_agent()
        await rag_manager.get_retriever()
        logger.info("✅ Web UI 启动完成")
    except Exception as e:
        logger.error(f"启动失败: {e}")

@app.on_event("shutdown")
async def shutdown_event():
    """关闭事件"""
    global _agent
    if _agent:
        logger.info("正在关闭 Agent...")
        try:
            await asyncio.wait_for(_agent.close(), timeout=3.0)
        except asyncio.TimeoutError:
            logger.warning("Agent 关闭超时")
        except Exception as e:
            logger.warning(f"关闭 Agent 时出错: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

