"""
Agent.py - AI Agent 核心模块（优化版）
"""

from logTitle import logTitle
from ChatOpenAI import ChatOpenAI
from logger import logger


class Agent:
    """AI Agent 核心类（支持复用）"""
    
    def __init__(self, model, mcpClients, sysprompt="", context=""):
        self.mcpClients = mcpClients
        self.model = model
        self.sys_prompt = sysprompt
        self.context = context
        self.llm = None
        self._initialized = False
    
    async def init(self):
        """异步初始化 Agent"""
        if self._initialized:
            logger.warning("Agent already initialized")
            return
        
        logTitle('TOOLS')
        
        for mcp in self.mcpClients:
            await mcp.init()
        
        all_tools = []
        for client in self.mcpClients:
            all_tools.extend(client.get_tools())
        
        self.llm = ChatOpenAI(
            self.model,
            system_prompt=self.sys_prompt,
            tools=all_tools,
            context=self.context
        )
        
        self._initialized = True
        logger.info("Agent initialized successfully")
    
    async def close(self, timeout: float = 5.0):
        """关闭 Agent"""
        if not self._initialized:
            return
        
        import asyncio
        
        async def close_all():
            for mcp in self.mcpClients:
                try:
                    await mcp.close()
                except Exception as e:
                    logger.warning(f"Error closing MCP client: {e}")
        
        try:
            await asyncio.wait_for(close_all(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("Timeout closing Agent")
        except Exception as e:
            logger.warning(f"Error closing Agent: {e}")
        
        self._initialized = False
    
    async def invoke(self, prompt: str, stream_callback=None):
        """执行任务"""
        if not self._initialized:
            raise Exception('Agent not initialized')
        
        logger.info(f"Invoking with prompt: {prompt[:100]}...")
        
        response = await self.llm.chat(prompt=prompt, stream_callback=stream_callback)
        
        while True:
            if len(response['toolCalls']) > 0:
                for tool_call in response['toolCalls']:
                    mcp = self._find_mcp_for_tool(tool_call['function']['name'])
                    
                    if mcp:
                        logTitle("TOOL USE")
                        print(f"Calling tool: {tool_call['function']['name']}")
                        
                        import json
                        try:
                            result = await mcp.call_tool(
                                tool_call['function']['name'],
                                json.loads(tool_call['function']['arguments'])
                            )
                            
                            result_str = self._format_tool_result(result)
                            print(f"Result: {result_str[:200]}...")
                            self.llm.appendToolResult(tool_call['id'], result_str)
                        except Exception as e:
                            error_msg = f"Error: {str(e)}"
                            print(error_msg)
                            self.llm.appendToolResult(tool_call['id'], error_msg)
                    else:
                        error_msg = f'Tool "{tool_call["function"]["name"]}" not found'
                        print(error_msg)
                        self.llm.appendToolResult(tool_call['id'], error_msg)
                
                response = await self.llm.chat(stream_callback=stream_callback)
                continue
            
            return response['content']
    
    def _find_mcp_for_tool(self, tool_name: str):
        """查找处理工具的 MCP 客户端"""
        for client in self.mcpClients:
            if any(t['name'] == tool_name for t in client.get_tools()):
                return client
        return None
    
    def _format_tool_result(self, result):
        """格式化工具结果"""
        import json
        if hasattr(result, 'content') and result.content:
            result_dict = {
                "content": result.content[0].text if result.content else "",
                "isError": getattr(result, 'isError', False)
            }
            return json.dumps(result_dict)
        return str(result)
    
    def is_initialized(self):
        """检查是否已初始化"""
        return self._initialized