import asyncio
from logTitle import logTitle
from ChatOpenAI import ChatOpenAI
from logger import logger

class Agent:
    """AI Agent 核心类"""

    def __init__(self, model, mcpClients, sysprompt="", context=""):
        self.mcpClients = mcpClients
        self.model = model
        self.sys_prompt = sysprompt
        self.context = context
        self.llm = None
        self._initialized = False
        self.tool_to_mcp = {}          # 新增：工具名 -> MCP客户端映射

    async def init(self):
        """异步初始化 Agent，建立工具映射表"""
        if self._initialized:
            logger.warning("Agent already initialized")
            return

        logTitle('TOOLS')
        for mcp in self.mcpClients:
            await mcp.init()

        all_tools = []
        # 新增：构建映射表
        self.tool_to_mcp.clear()
        for client in self.mcpClients:
            for tool in client.get_tools():
                tool_name = tool['name']
                # 若同名工具已存在，记录警告并保留第一个（或根据需求覆盖）
                if tool_name in self.tool_to_mcp:
                    logger.warning(f"Duplicate tool name '{tool_name}' from {client.name}, keeping first mapping")
                else:
                    self.tool_to_mcp[tool_name] = client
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

        async def close_all():
            for mcp in self.mcpClients:
                try:
                    await mcp.close()
                except Exception as e:
                    logger.warning(f"Error closing MCP client {getattr(mcp, 'name', 'unknown')}: {e}")

        try:
            await asyncio.wait_for(close_all(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("Timeout closing Agent")
        except Exception as e:
            logger.warning(f"Error closing Agent: {e}")
        finally:
            self._initialized = False
            logger.info("Agent closed")

    async def invoke(self, prompt: str, stream_callback=None):
        """执行任务"""
        if not self._initialized:
            raise Exception('Agent not initialized')
        #logger.info(f"Invoking with prompt: {prompt[:100]}...")

        response = await self.llm.chat(prompt=prompt, stream_callback=stream_callback)

        while True:
            if len(response['toolCalls']) > 0:
                for tool_call in response['toolCalls']:
                    # 修改：直接通过映射表查找，O(1)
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
                            #print(f"Result: {result_str[:200]}...")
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
        """O(1) 查找工具对应的 MCP 客户端"""
        return self.tool_to_mcp.get(tool_name)   # 直接字典查找

    def _format_tool_result(self, result):
        import json
        if hasattr(result, 'content') and result.content:
            result_dict = {
                "content": result.content[0].text if result.content else "",
                "isError": getattr(result, 'isError', False)
            }
            return json.dumps(result_dict)
        return str(result)

    def is_initialized(self):
        return self._initialized

        