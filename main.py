"""
main.py - 项目主入口文件

该文件是整个 RAG Agent 系统的入口点，负责：
1. 配置系统参数（代理、模型、路径等）
2. 初始化 RAG 检索器，从 knowledge 目录加载文档
3. 创建 MCP 客户端（文件系统、网络请求等）
4. 初始化 Agent 并执行用户任务
5. 处理执行结果

工作流程：
knowledge/*.md → 向量化 → 存储 → 检索相关上下文 → Agent 执行 → 输出结果
"""

from MCPClient import MCPClient
from Agent import Agent
import os
from logTitle import logTitle
from EmbeddingRetriver import EmbeddingRetriever
import asyncio
import dotenv

# 加载环境变量
# .env 文件应包含：
# - API_KEY: LLM API 密钥
# - BASE_URL: LLM API 地址
# - SILICON_KEY: 硅基流动 API 密钥（用于嵌入）
# - EMBEDDING_MODEL: 嵌入模型名称
dotenv.load_dotenv()

# ========== 网络代理配置 ==========
# 设置 HTTP/HTTPS 代理（用于访问外部 API）
# 注意：如果不需要代理，可以注释掉这两行
# 代理地址格式：http://127.0.0.1:7890（根据你的代理软件调整）
#os.environ["HTTP_PROXY"] = "http://127.0.0.1:7890"
#os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"

# ========== 模型配置 ==========
# 从环境变量读取嵌入模型名称
# 默认使用 BAAI/bge-large-zh-v1.5（中文优化模型）
emb_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5")

# 从环境变量读取 LLM 模型名称
# 默认使用硅基流动的 DeepSeek 模型（免费）
llm_model = os.getenv("LLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# 获取当前工作目录
# 用于文件系统 MCP 服务器的根路径
current_dir = os.getcwd()

# ========== MCP 客户端配置 ==========
# 创建网络请求 MCP 客户端
# 使用 uvx 运行 mcp-server-fetch（Python 包）
# 提供 fetch_url 等网络请求工具
fetchMCP = MCPClient(
    name="fetch",           # 客户端名称
    command="uvx",          # 使用 uvx 运行 Python 包
    args=['mcp-server-fetch']  # 包名
)

# 创建文件系统 MCP 客户端
# 使用 npx 运行 @modelcontextprotocol/server-filesystem（Node.js 包）
# 提供文件读写、目录列表等工具
# 文件系统 MCP 客户端（需要 Node.js，暂时禁用）
# 创建文件系统 MCP 客户端
fileMCP = MCPClient(
    name="file",
    command="npx",
    args=['-y', '@modelcontextprotocol/server-filesystem', current_dir]
)

# 打印当前工作目录，用于确认文件系统路径
print(f'current_dir is {current_dir}')

# ========== 用户任务定义 ==========
# 定义 Agent 需要执行的任务
# 这是一个多步骤任务：
# 1. 从 knowledge 目录查找 Chelsey Dietrich 的信息
# 2. 总结信息并创作一个故事
# 3. 保存到指定文件
TASK = f"""
        告诉我 Chelsey Dietrich 的信息,先从我给你的文件中中找到相关信息,信息在 knowledge 目录下,总结后创作一个关于她的故事
        把故事和她的基本信息保存到{current_dir}/antonette.md,输出一个漂亮md文件
        """


async def main():
    """
    主函数 - 程序入口点
    
    执行流程：
    1. 从 knowledge 目录加载文档并建立 RAG 索引
    2. 检索与任务相关的上下文
    3. 创建并初始化 Agent
    4. 执行任务
    5. 返回结果
    
    Returns:
        str: Agent 执行结果（最终响应文本）
    
    Raises:
        Exception: 如果初始化失败或执行出错
    """
    # 步骤1：获取 RAG 上下文
    # 从 knowledge 目录加载文档，检索与 TASK 相关的内容
    # 这些上下文会增强 Agent 的知识
    context = await retriveContext()
    
    # 打印上下文信息（用于调试）
    logTitle("Retrieved Context")
    print(context)
    
    # 步骤2：初始化 Agent
    logTitle("init Agent")
    
    # 创建 Agent 实例
    # 参数：
    #   - llm_model: 使用的 LLM 模型
    #   - [fetchMCP, fileMCP]: MCP 客户端列表（提供工具）
    #   - context: RAG 检索到的上下文
    agent = Agent(
        model=llm_model,
        mcpClients=[fetchMCP, fileMCP],
        context=context
    )
    
    # 初始化 Agent
    # 这步会：
    # 1. 连接所有 MCP 服务器
    # 2. 收集所有可用工具
    # 3. 创建 LLM 实例
    await agent.init()
    
    logTitle("init Agent finish")
    
    # 步骤3：执行任务
    # Agent 会自动处理工具调用循环
    # 直到获得最终答案
    response = await agent.invoke(TASK)
    
    # 步骤4：返回结果
    return response


async def retriveContext():
    """
    检索上下文信息（RAG 核心功能）
    
    执行步骤：
    1. 创建嵌入检索器实例
    2. 遍历 knowledge 目录中的所有文件
    3. 读取文件内容并生成向量嵌入
    4. 使用任务描述作为查询，检索最相关的 top-k 个文档
    5. 返回检索到的上下文
    
    Returns:
        str: 检索到的上下文（多个文档拼接）
        如果 knowledge 目录不存在或为空，返回空字符串
    
    Note:
        - 支持的文件格式：.txt, .md 等文本文件
        - 向量存储在内存中，每次运行都需要重新索引
        - 检索结果会作为系统上下文传递给 Agent
    """
    # 创建嵌入检索器实例
    # 使用配置的嵌入模型（如 BAAI/bge-large-zh-v1.5）
    embeddingRetriever = EmbeddingRetriever(model=emb_model)
    
    # 构建 knowledge 目录的完整路径
    knowledgeDir = os.path.join(current_dir, 'knowledge')
    
    # 检查目录是否存在
    if not os.path.exists(knowledgeDir):
        print(f"Warning: knowledge directory not found at {knowledgeDir}")
        print("RAG functionality will be disabled")
        return ""  # 返回空上下文
    
    # 步骤1：遍历并索引所有文档
    print(f"Loading documents from {knowledgeDir}")
    file_count = 0
    
    for file in os.listdir(knowledgeDir):
        # 只处理文本文件（可以添加更多扩展名）
        if file.endswith(('.txt', '.md', '.rst', '.json')):
            file_path = os.path.join(knowledgeDir, file)
            
            try:
                # 读取文件内容
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                
                # 跳过空文件
                if not text.strip():
                    print(f"  Skipping empty file: {file}")
                    continue
                
                # 生成向量嵌入并存储
                # 这会调用嵌入 API 并将结果存入 VectorStore
                await embeddingRetriever.embedDocument(text)
                file_count += 1
                print(f"  Indexed: {file} ({len(text)} chars)")
                
            except Exception as e:
                print(f"  Error reading {file}: {e}")
    
    print(f"Indexed {file_count} documents")
    
    # 如果没有索引任何文档，返回空上下文
    if file_count == 0:
        print("No documents indexed, RAG disabled")
        return ""
    
    # 步骤2：检索与任务相关的文档
    # 使用 TASK 作为查询，找到最相关的 topk 个文档
    topk = 3  # 检索前 3 个最相关的文档
    print(f"Retrieving top {topk} relevant documents for task...")
    
    try:
        # 执行检索
        context_list = await embeddingRetriever.retrive(TASK, topk)
        
        # 将检索结果拼接为字符串
        # 每个文档之间用分隔符分开，便于 Agent 理解
        context = "\n\n---\n\n".join(context_list)
        
        print(f"Retrieved {len(context_list)} documents")
        
        return context
        
    except Exception as e:
        print(f"Error during retrieval: {e}")
        return ""  # 检索失败时返回空上下文


# ========== 程序入口 ==========
if __name__ == "__main__":
    """
    程序执行入口
    
    使用 asyncio.run() 运行异步主函数
    捕获并处理可能的异常
    """
    try:
        # 运行主函数
        # asyncio.run() 会创建新的事件循环并执行 main()
        result = asyncio.run(main())
        
        # 打印最终结果
        print("\n" + "="*50)
        print("Agent Response:")
        print("="*50)
        print(result)
        print("="*50)
        
    except KeyboardInterrupt:
        # 处理用户中断（Ctrl+C）
        print("\n\nProgram interrupted by user")
        
    except Exception as e:
        # 处理其他异常
        print(f"\n\nError occurred: {e}")
        import traceback
        traceback.print_exc()  # 打印完整的错误堆栈
        
    finally:
        # 清理工作
        print("\nProgram finished")