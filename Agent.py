"""
Agent.py - AI Agent 核心模块

该模块实现了基于 MCP (Model Context Protocol) 的 AI Agent，主要功能：
1. 管理多个 MCP 客户端，提供工具调用能力
2. 与 LLM 交互，自动处理工具调用循环
3. 支持 RAG 检索增强的上下文
4. 自动管理资源生命周期

工作流程：
1. 初始化：连接所有 MCP 服务器，收集可用工具
2. 对话循环：用户输入 → LLM 判断 → 执行工具 → 继续对话 → 返回结果
3. 清理：关闭所有 MCP 连接
"""

from logTitle import logTitle
from ChatOpenAI import ChatOpenAI


class Agent:
    """
    AI Agent 核心类
    
    负责协调 LLM 和 MCP 工具，实现自动化任务执行。
    支持多工具并行调用，自动处理工具调用循环。
    
    Attributes:
        mcpClients (list): MCP 客户端列表，每个客户端对应一个工具服务器
        model (str): LLM 模型名称，如 "deepseek-ai/DeepSeek-V3"
        sys_prompt (str): 系统提示词，定义 Agent 的行为和角色
        context (str): RAG 检索到的上下文信息，增强 LLM 的知识
        llm (ChatOpenAI): LLM 客户端实例，用于与模型交互
    """
    
    def __init__(self, model, mcpClients, sysprompt="", context=""):
        """
        初始化 Agent 实例
        
        Args:
            model (str): LLM 模型名称
            mcpClients (list): MCP 客户端列表
            sysprompt (str, optional): 系统提示词，默认为空
            context (str, optional): RAG 检索的上下文，默认为空
        """
        # 保存 MCP 客户端列表
        # 每个 MCPClient 对象代表一个工具服务器（如文件系统、网络请求等）
        self.mcpClients = mcpClients
        
        # 保存模型名称
        self.model = model
        
        # 保存系统提示词
        self.sys_prompt = sysprompt
        
        # 保存上下文信息（来自 RAG 检索）
        self.context = context
        
        # LLM 实例初始为 None，在 init() 方法中创建
        self.llm = None
        
    async def init(self):
        """
        异步初始化 Agent
        
        执行步骤：
        1. 打印工具列表标题（日志）
        2. 初始化所有 MCP 客户端（连接服务器）
        3. 收集所有 MCP 客户端的工具定义
        4. 创建 ChatOpenAI 实例，传入所有工具
        
        Raises:
            Exception: 如果 MCP 客户端连接失败或工具收集失败
        """
        # 打印工具列表标题，用于日志输出
        logTitle('TOOLS')
        
        # 初始化所有 MCP 客户端
        # 每个 MCP 客户端会连接到对应的服务器（如 filesystem、fetch 等）
        for mcp in self.mcpClients:
            await mcp.init()
            
        # 收集所有工具
        # 每个 MCP 客户端提供一组工具（如 read_file、write_file、fetch_url 等）
        all_tools = []
        for client in self.mcpClients:
            # get_tools() 返回工具定义列表，格式为：
            # [
            #     {
            #         "name": "工具名称",
            #         "description": "工具描述",
            #         "inputSchema": {...}  # 参数 schema
            #     },
            #     ...
            # ]
            all_tools.extend(client.get_tools())
        
        # 创建 LLM 实例
        # ChatOpenAI 负责实际的 LLM 调用和对话历史管理
        self.llm = ChatOpenAI(
            self.model,                    # 模型名称
            system_prompt=self.sys_prompt, # 系统提示词
            tools=all_tools,               # 所有可用工具
            context=self.context           # RAG 上下文
        )
        
    async def close(self):
        """
        异步关闭 Agent，释放所有资源
        
        关闭所有 MCP 客户端连接，清理子进程等资源。
        即使某个客户端关闭失败，也会继续关闭其他客户端（容错处理）。
        """
        # 遍历所有 MCP 客户端
        for mcp in self.mcpClients:
            try:
                # 尝试关闭客户端
                # 这会关闭与 MCP 服务器的连接，清理子进程
                await mcp.close()
            except Exception as e:
                # 如果某个客户端关闭失败，打印警告但不中断
                # 确保其他客户端仍能正常关闭
                print(f"Warning: Error closing MCP client: {e}")
        
    async def invoke(self, prompt: str):
        """
        执行 Agent 的主要逻辑
        
        这是 Agent 的核心方法，处理用户输入并返回最终响应。
        支持自动工具调用循环，直到 LLM 不再需要调用工具为止。
        
        工作流程：
        1. 检查 Agent 是否已初始化
        2. 首次调用 LLM，传入用户提示词
        3. 进入循环：
           a. 检查 LLM 响应中是否有工具调用
           b. 如果有工具调用：
              - 找到处理该工具的 MCP 客户端
              - 执行工具调用
              - 将工具结果添加到 LLM 的消息历史
              - 继续调用 LLM（不传 prompt）
           c. 如果没有工具调用，退出循环
        4. 返回最终的文本响应
        
        Args:
            prompt (str): 用户输入的任务描述
            
        Returns:
            str: Agent 的最终响应文本
            
        Raises:
            Exception: 如果 Agent 未初始化（未调用 init()）
        """
        # 检查 Agent 是否已初始化
        if not self.llm:
            raise Exception('Agent not initialized')
    
        # 第一步：首次调用 LLM，传入用户提示词
        # 返回包含 content（文本）和 toolCalls（工具调用）的字典
        response = await self.llm.chat(prompt=prompt)
        
        # 第二步：进入工具调用循环
        # 只要 LLM 返回了工具调用，就继续执行
        while True:
            # 检查是否有工具调用
            # toolCalls 格式：
            # [
            #     {
            #         "id": "call_abc123",
            #         "function": {
            #             "name": "read_file",
            #             "arguments": "{\"path\":\"/path/to/file\"}"
            #         }
            #     },
            #     ...
            # ]
            if len(response['toolCalls']) > 0:
                # 处理所有工具调用（可能多个工具并行）
                for tool_call in response['toolCalls']:
                    # 查找能够处理该工具的 MCP 客户端
                    # 遍历所有客户端，找到包含该工具定义的客户端
                    mcp = next(
                        (
                            client for client in self.mcpClients 
                            if any(
                                t['name'] == tool_call['function']['name'] 
                                for t in client.get_tools()
                            )
                        ),
                        None  # 如果没找到，返回 None
                    )
                    
                    if mcp:
                        # 找到对应的 MCP 客户端，执行工具调用
                        logTitle("TOOL USE")
                        print(f"Calling tool: {tool_call['function']['name']}")
                        print(f"Arguments: {tool_call['function']['arguments']}")
                        
                        import json
                        # 调用 MCP 客户端的工具
                        # 注意：arguments 是 JSON 字符串，需要解析为字典
                        result = await mcp.call_tool(
                            tool_call['function']['name'], 
                            json.loads(tool_call['function']['arguments'])
                        )
                        
                        # 将工具结果转换为字符串格式
                        # 结果格式可能因 MCP 客户端而异，统一转换为 JSON 字符串
                        result_str = ""
                        
                        # 检查结果对象的结构
                        # MCP 标准结果包含 content 列表和 isError 标志
                        if hasattr(result, 'content') and result.content:
                            # 只取第一个内容的文本
                            # 多个内容的情况较少见，简化处理
                            result_dict = {
                                "content": result.content[0].text if result.content else "",
                                "isError": getattr(result, 'isError', False)
                            }
                            result_str = json.dumps(result_dict)
                        else:
                            # 如果结果不符合预期，直接转换为字符串
                            result_str = str(result)
                            
                        print(f"Result: {result_str}")
                        
                        # 将工具结果添加到 LLM 的消息历史
                        # 这样 LLM 就能看到工具的执行结果
                        self.llm.appendToolResult(tool_call['id'], result_str)
                    else:
                        # 找不到处理该工具的客户端
                        # 向 LLM 报告错误
                        self.llm.appendToolResult(tool_call['id'], 'Tool not found')
                
                # 工具调用完成后，继续与 LLM 对话
                # 不传入 prompt，因为工具结果已经添加到消息历史
                # LLM 会根据工具结果生成新的响应
                response = await self.llm.chat()
                continue  # 继续循环，检查新的响应中是否还有工具调用
            
            # 没有工具调用，对话结束
            # 关闭所有 MCP 连接，释放资源
            await self.close()
            
            # 返回最终的文本响应
            return response['content']