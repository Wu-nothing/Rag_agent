"""
MCPClient.py - MCP 协议客户端实现

该模块实现了 MCP (Model Context Protocol) 客户端，负责：
1. 连接和管理 MCP 服务器进程
2. 获取服务器提供的工具列表
3. 执行远程工具调用
4. 管理连接生命周期

MCP 是一个标准化协议，允许 AI 应用与外部工具服务器通信。
每个 MCP 服务器可以提供一组工具（如文件操作、网络请求等）。
"""

import asyncio
from typing import Optional
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class MCPClient:
    """
    MCP 协议客户端
    
    管理与 MCP 服务器的连接，提供工具列表获取和工具调用功能。
    每个 MCPClient 实例对应一个 MCP 服务器进程。
    
    Attributes:
        name (str): 客户端名称，用于标识（如 "filesystem", "fetch"）
        command (str): 启动服务器的命令（如 "uvx", "npx", "python"）
        args (list): 命令参数列表
        session (Optional[ClientSession]): MCP 客户端会话
        exit_stack (AsyncExitStack): 异步上下文管理器栈，用于资源清理
        tools (list): 从服务器获取的工具定义列表
        stdio (any): stdio 传输的读取端
        write (any): stdio 传输的写入端
    """
    
    def __init__(self, name, command, args):
        """
        初始化 MCP 客户端
        
        Args:
            name (str): 客户端名称，用于标识和日志
            command (str): 启动服务器的命令
                - "uvx": Python 包运行器（用于 Python MCP 服务器）
                - "npx": Node.js 包运行器（用于 Node.js MCP 服务器）
                - "python": Python 解释器
            args (list): 命令参数列表
                - 例如: ['mcp-server-fetch'] 或 ['-y', '@modelcontextprotocol/server-filesystem', '/path']
        """
        self.name = name                    # 客户端标识
        self.command = command              # 启动命令
        self.args = args                    # 命令参数
        
        # 会话对象，用于与服务器通信
        # 初始为 None，在 connect_to_server() 中赋值
        self.session: Optional[ClientSession] = None
        
        # 异步退出栈，用于自动清理多个异步上下文
        # 可以同时管理多个异步资源，确保正确释放
        self.exit_stack = AsyncExitStack()
        
        # 工具定义列表
        # 格式: [
        #     {
        #         "name": "工具名称",
        #         "description": "工具描述",
        #         "inputSchema": {...}  # JSON Schema 格式的参数定义
        #     }
        # ]
        self.tools = []
        
        # stdio 传输对象（在连接时赋值）
        self.stdio = None   # 读取端
        self.write = None   # 写入端
    
    async def init(self):
        """
        异步初始化客户端
        
        建立与 MCP 服务器的连接，获取可用工具列表。
        这是使用客户端前必须调用的方法。
        
        Returns:
            None
            
        Raises:
            Exception: 如果连接失败或服务器返回错误
        """
        # 连接到 MCP 服务器
        await self.connect_to_server()
    
    async def close(self):
        """
        异步关闭客户端，释放所有资源
        
        关闭会话，清理子进程，释放 stdio 连接。
        使用容错机制，即使某些资源关闭失败也会继续。
        
        Returns:
            None
        """
        try:
            # 清空会话引用
            self.session = None
            
            # 安全关闭异步退出栈
            # exit_stack 管理了所有异步上下文（stdio、session等）
            if hasattr(self, 'exit_stack'):
                try:
                    # aclose() 会自动关闭所有注册的异步上下文
                    # 包括 stdio 连接和 ClientSession
                    await self.exit_stack.aclose()
                except Exception as e:
                    # 忽略关闭过程中的异常
                    # 确保不会因为关闭失败而影响其他清理
                    pass
        except Exception as e:
            # 最外层异常捕获，确保 close() 不会抛出异常
            pass
    
    def get_tools(self):
        """
        获取客户端提供的工具列表
        
        Returns:
            list: 工具定义列表，每个工具包含 name, description, inputSchema
        """
        return self.tools
    
    async def call_tool(self, name: str, params: dict):
        """
        调用远程工具
        
        Args:
            name (str): 工具名称
            params (dict): 工具参数（字典格式）
            
        Returns:
            object: 工具执行结果，格式由 MCP 服务器定义
                - 通常包含 content 列表和 isError 标志
                
        Raises:
            Exception: 如果调用失败或服务器返回错误
        """
        # 通过会话调用工具
        # session.call_tool 会发送请求到 MCP 服务器并等待响应
        return await self.session.call_tool(name=name, arguments=params)
    
    async def connect_to_server(self):
        """
        连接到 MCP 服务器
        
        执行步骤：
        1. 创建服务器参数（命令和参数）
        2. 建立 stdio 传输通道
        3. 创建客户端会话
        4. 初始化会话
        5. 获取工具列表
        6. 转换工具格式并保存
        
        使用 AsyncExitStack 管理所有异步资源，确保正确清理。
        
        Returns:
            None
            
        Raises:
            Exception: 如果连接失败或服务器响应错误
        """
        # 步骤1：创建服务器参数
        # StdioServerParameters 定义了如何启动 MCP 服务器进程
        server_params = StdioServerParameters(
            command=self.command,   # 启动命令（如 "uvx" 或 "npx"）
            args=self.args          # 命令参数
        )
        
        # 步骤2：建立 stdio 传输通道
        # stdio_client 创建一个异步上下文管理器，管理子进程的 stdin/stdout/stderr
        # enter_async_context 会启动子进程并返回传输对象
        stdio_transport = await self.exit_stack.enter_async_context(
            stdio_client(server_params)
        )
        
        # 解包传输对象
        # stdio_transport 是一个元组: (read_stream, write_stream)
        self.stdio, self.write = stdio_transport
        
        # 步骤3：创建客户端会话
        # ClientSession 封装了 MCP 协议的请求/响应逻辑
        self.session = await self.exit_stack.enter_async_context(
            ClientSession(self.stdio, self.write)
        )
        
        # 步骤4：初始化会话
        # 发送初始化请求，协商协议版本和能力
        await self.session.initialize()
        
        # 步骤5：获取工具列表
        # 向服务器请求所有可用工具
        response = await self.session.list_tools()
        tools = response.tools  # tools 是 Tool 对象的列表
        
        # 步骤6：转换工具格式
        # MCP SDK 返回的是 Tool 对象，需要转换为字典格式
        # 这样便于后续处理（如 JSON 序列化、传递给 LLM）
        self.tools = []
        
        for tool in tools:
            # 将每个 Tool 对象转换为字典
            # 使用 getattr 确保安全获取属性（兼容不同版本）
            tool_dict = {
                # 工具名称（必需）
                "name": tool.name if hasattr(tool, 'name') else str(tool),
                
                # 工具描述（可选，用于 LLM 理解工具用途）
                "description": tool.description if hasattr(tool, 'description') else "",
                
                # 输入参数的 JSON Schema
                # 定义了工具需要哪些参数及其类型
                "inputSchema": tool.inputSchema if hasattr(tool, 'inputSchema') else {}
            }
            self.tools.append(tool_dict)
        
        # 打印连接成功信息
        print(f"\nConnected to server '{self.name}' with tools:", 
              [tool.name for tool in tools])


# 使用示例和测试代码
if __name__ == '__main__':
    """
    演示如何使用 MCPClient
    
    创建文件系统客户端并列出可用工具
    """
    import os
    import asyncio
    
    async def test_mcp_client():
        # 创建文件系统 MCP 客户端
        # 使用 npx 运行 @modelcontextprotocol/server-filesystem
        current_dir = os.getcwd()
        file_mcp = MCPClient(
            name="filesystem",
            command="npx",
            args=['-y', '@modelcontextprotocol/server-filesystem', current_dir]
        )
        
        # 初始化客户端
        await file_mcp.init()
        
        # 获取工具列表
        tools = file_mcp.get_tools()
        print(f"\nAvailable tools:")
        for tool in tools:
            print(f"  - {tool['name']}: {tool['description']}")
        
        # 测试调用工具（示例）
        # result = await file_mcp.call_tool("list_directory", {"path": current_dir})
        # print(f"Result: {result}")
        
        # 关闭客户端
        await file_mcp.close()
    
    # 运行测试
    asyncio.run(test_mcp_client())