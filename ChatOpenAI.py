"""
ChatOpenAI.py - OpenAI API 封装模块

该模块封装了与OpenAI兼容API的交互，支持：
1. 流式对话
2. 工具调用（Function Calling）
3. 对话历史管理
4. 工具结果追加
"""

import openai
from openai import OpenAI
import dotenv
import os
from logTitle import logTitle

# 加载.env文件中的环境变量
dotenv.load_dotenv()


class ChatOpenAI:
    """
    OpenAI兼容API的聊天客户端
    
    支持功能：
    - 流式响应处理
    - 工具调用（Function Calling）
    - 对话上下文管理
    - 自动处理工具调用结果
    
    Attributes:
        model (str): 模型名称，如 "openai/gpt-4o-mini"
        tools (list): 可用工具列表
        system_prompt (str): 系统提示词
        context (str): 上下文信息（RAG检索结果）
        llm (OpenAI): OpenAI客户端实例
        message (list): 对话历史消息列表
    """
    
    def __init__(self, model_name: str, tools=[], system_prompt: str = "", context: str = ""):
        """
        初始化ChatOpenAI实例
        
        Args:
            model_name (str): 模型名称
            tools (list, optional): 工具定义列表，默认为空列表
            system_prompt (str, optional): 系统提示词，默认为空
            context (str, optional): 上下文信息，默认为空
        """
        # 从环境变量获取API配置
        api_key = os.getenv("API_KEY")      # API密钥
        base_url = os.getenv("BASE_URL")    # API基础URL（支持代理或自定义端点）
        
        # 保存实例属性
        self.model = model_name
        self.tools = tools
        self.system_prompt = system_prompt
        self.context = context
        
        # 初始化OpenAI客户端
        # 支持自定义base_url，可用于：
        # 1. 使用代理服务
        # 2. 使用第三方兼容API（如SiliconFlow、DeepSeek等）
        self.llm = openai.OpenAI(api_key=api_key, base_url=base_url)
        
        # 初始化消息列表
        # 格式参考OpenAI API标准：
        # [
        #   {"role": "system", "content": "..."},
        #   {"role": "user", "content": "..."},
        #   {"role": "assistant", "content": "...", "tool_calls": [...]},
        #   {"role": "tool", "content": "...", "tool_call_id": "..."}
        # ]
        self.message = []
        
        # 如果提供了系统提示词，添加到消息列表
        if system_prompt:
            self.message.append({"role": "system", "content": system_prompt})
        
        # 如果提供了上下文，作为系统消息添加
        if context:
            self.message.append({"role": "system", "content": f"相关上下文信息：\n{context}"})
    
    async def chat(self, prompt=None):
        """
        执行聊天对话
        
        支持两种调用方式：
        1. 首次调用：传入prompt，添加用户消息后请求LLM
        2. 后续调用：不传prompt，基于已有消息历史继续对话（用于工具调用后的继续）
        
        Args:
            prompt (str, optional): 用户输入的消息，默认为None
            
        Returns:
            dict: 包含以下字段的字典
                - content (str): LLM返回的文本内容
                - toolCalls (list): 工具调用列表，每个元素包含：
                    - id (str): 工具调用ID
                    - function.name (str): 工具名称
                    - function.arguments (str): 工具参数（JSON字符串）
        
        Raises:
            Exception: 如果LLM请求失败，会抛出异常
        """
        logTitle(f"Chat")
        
        # 步骤1：添加用户消息到历史（如果有）
        if prompt:
            self.message.append({"role": "user", "content": prompt})
        
        # 步骤2：创建流式请求
        # 使用stream=True获取流式响应，可以实时处理文本和工具调用
        stream = self.llm.chat.completions.create(
            model=self.model,                           # 使用的模型
            messages=self.message,                      # 完整的对话历史
            tools=self.getToolsDefinition(),            # 工具定义（如果有）
            stream=True                                 # 启用流式响应
        )
        
        # 步骤3：初始化结果变量
        content = ""        # 累积的文本内容
        toolCalls = []      # 累积的工具调用（可能多个工具并行调用）
        
        # 步骤4：处理流式响应
        # OpenAI流式响应格式：
        # 每个chunk包含delta对象，可能包含content或tool_calls
        for chunk in stream:
            delta = chunk.choices[0].delta
            
            # 处理文本内容（每次可能只返回一小部分）
            if delta.content:
                # 安全地获取内容块（确保不为None）
                contentChunk = delta.content if delta.content else ""
                content += contentChunk
            
            # 处理工具调用（可能多个工具，每个工具的数据分多次传输）
            if delta.tool_calls:
                for toolCallChunk in delta.tool_calls:
                    # 确保列表长度足够（支持多个工具并行调用）
                    if len(toolCalls) <= toolCallChunk.index:
                        toolCalls.append({
                            "id": "",
                            "function": {"name": "", "arguments": ""}
                        })
                    
                    currentCall = toolCalls[toolCallChunk.index]
                    
                    # 累加工具调用ID（通常一次传输完整）
                    if toolCallChunk.id:
                        currentCall["id"] += toolCallChunk.id
                    
                    # 累加工具名称（通常一次传输完整）
                    if toolCallChunk.function.name:
                        currentCall["function"]["name"] += toolCallChunk.function.name
                    
                    # 累加工具参数（JSON字符串，可能分多次传输）
                    if toolCallChunk.function.arguments:
                        currentCall["function"]["arguments"] += toolCallChunk.function.arguments
        
        # 步骤5：保存助手的响应到消息历史
        # 注意：如果有工具调用，tool_calls字段不能为None，需要是列表或省略
        assistant_message = {
            "role": "assistant",
            "content": content
        }
        
        # 如果有工具调用，添加到消息中
        if toolCalls:
            assistant_message["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": call["function"]
                }
                for call in toolCalls
            ]
        
        self.message.append(assistant_message)
        
        # 步骤6：返回结果
        return {
            "content": content,      # 文本响应
            "toolCalls": toolCalls   # 工具调用列表
        }
    
    def appendToolResult(self, toolCallId: str, toolOutput: str):
        """
        添加工具执行结果到消息历史
        
        在Agent执行完工具后，需要将结果返回给LLM继续对话
        
        Args:
            toolCallId (str): 工具调用的唯一ID，用于匹配对应的工具调用
            toolOutput (str): 工具执行的结果（字符串格式）
        
        Note:
            根据OpenAI API规范，工具结果消息的格式为：
            {
                "role": "tool",
                "tool_call_id": "call_xxx",
                "content": "工具执行结果"
            }
        """
        # 可选：检查是否已存在相同tool_call_id的结果（避免重复）
        # 目前注释掉，允许添加多个结果
        # for msg in self.message:
        #     if msg.get("role") == "tool" and msg.get("tool_call_id") == toolCallId:
        #         return  # 已存在，不再添加
        
        # 添加工具结果到消息历史
        self.message.append({
            "role": "tool",
            "content": toolOutput,
            "tool_call_id": toolCallId
        })
    
    def getToolsDefinition(self):
        """
        获取工具定义，转换为OpenAI API要求的格式
        
        OpenAI工具定义格式：
        {
            "type": "function",
            "function": {
                "name": "工具名称",
                "description": "工具描述",
                "parameters": {
                    "type": "object",
                    "properties": {...},
                    "required": [...]
                }
            }
        }
        
        Returns:
            list: 符合OpenAI API规范的工具定义列表，如果没有工具则返回None
        """
        # 如果没有工具，返回None（OpenAI API期望tools为None或省略）
        if not self.tools:
            return None
        
        # 转换工具格式
        return [
            {
                "type": "function",
                "function": {
                    "name": tool['name'],
                    "description": tool['description'],
                    "parameters": tool['inputSchema']
                }
            }
            for tool in self.tools
        ]
    
    def get_message_history(self):
        """
        获取完整的消息历史（用于调试或外部使用）
        
        Returns:
            list: 消息历史列表
        """
        return self.message.copy()
    
    def clear_history(self):
        """
        清空消息历史（保留系统提示词和上下文）
        
        注意：此方法会保留system_prompt和context，只清空对话历史
        """
        self.message = []
        
        # 重新添加系统提示词
        if self.system_prompt:
            self.message.append({"role": "system", "content": self.system_prompt})
        
        # 重新添加上下文
        if self.context:
            self.message.append({"role": "system", "content": f"相关上下文信息：\n{self.context}"})


if __name__ == '__main__':
    """
    测试代码
    """
    import asyncio
    
    async def test():
        # 使用硅基流动的模型进行测试
        prompt = "你是谁"
        # 模型名称从环境变量读取
        model_name = os.getenv("LLM_MODEL", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
        llm = ChatOpenAI(model_name)
        res = await llm.chat(prompt=prompt)
        print(res)
        return res
    
    # 运行测试
    result = asyncio.run(test())
    print(result)