"""
MCPClient.py - MCP 协议客户端实现
"""

import asyncio
from typing import Optional
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class MCPClient:
    """MCP 协议客户端 - 管理与 MCP 服务器的连接"""
    
    def __init__(self, name, command, args):
        self.name = name
        self.command = command
        self.args = args
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()
        self.tools = []
        self.stdio = None
        self.write = None
    
    async def init(self):
        """初始化客户端，连接服务器并获取工具列表"""
        await self.connect_to_server()
    
    async def close(self):
        """关闭客户端，释放资源"""
        try:
            self.session = None
            if hasattr(self, 'exit_stack'):
                try:
                    await self.exit_stack.aclose()
                except Exception:
                    pass
        except Exception:
            pass
    
    def get_tools(self):
        """获取工具列表"""
        return self.tools
    
    async def call_tool(self, name: str, params: dict):
        """调用远程工具"""
        return await self.session.call_tool(name=name, arguments=params)
    
    async def connect_to_server(self):
        """连接到 MCP 服务器"""
        server_params = StdioServerParameters(
            command=self.command,
            args=self.args
        )
        
        stdio_transport = await self.exit_stack.enter_async_context(
            stdio_client(server_params)
        )
        
        self.stdio, self.write = stdio_transport
        
        self.session = await self.exit_stack.enter_async_context(
            ClientSession(self.stdio, self.write)
        )
        
        await self.session.initialize()
        
        response = await self.session.list_tools()
        tools = response.tools
        
        self.tools = []
        for tool in tools:
            tool_dict = {
                "name": tool.name if hasattr(tool, 'name') else str(tool),
                "description": tool.description if hasattr(tool, 'description') else "",
                "inputSchema": tool.inputSchema if hasattr(tool, 'inputSchema') else {}
            }
            self.tools.append(tool_dict)
        
        print(f"\nConnected to server '{self.name}' with tools:", 
              [tool.name for tool in tools])


if __name__ == '__main__':
    import os
    import asyncio
    
    async def test_mcp_client():
        current_dir = os.getcwd()
        file_mcp = MCPClient(
            name="filesystem",
            command="npx",
            args=['-y', '@modelcontextprotocol/server-filesystem', current_dir]
        )
        
        await file_mcp.init()
        tools = file_mcp.get_tools()
        print(f"\nAvailable tools:")
        for tool in tools:
            print(f"  - {tool['name']}: {tool['description']}")
        
        await file_mcp.close()
    
    asyncio.run(test_mcp_client())