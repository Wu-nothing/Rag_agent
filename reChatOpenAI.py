"""
ChatOpenAI.py - OpenAI API 封装（支持流式输出和历史持久化）
"""

import openai
import json
import os
from typing import Optional, List, Dict, Any
from config import Config
from logger import logger


class ChatOpenAI:
    """聊天客户端（支持流式输出）"""
    
    def __init__(self, model_name: str, tools=[], system_prompt: str = "", context: str = ""):
        self.model = model_name
        self.tools = tools
        self.system_prompt = system_prompt
        self.context = context
        self.streaming = True  # 启用流式输出
        
        self.llm = openai.OpenAI(
            api_key=Config.API_KEY,
            base_url=Config.BASE_URL
        )
        
        self.message = []
        
        if system_prompt:
            self.message.append({"role": "system", "content": system_prompt})
        
        if context:
            self.message.append({"role": "system", "content": f"相关上下文信息：\n{context}"})
    
    async def chat(self, prompt: str = None, stream_callback=None):
        """执行聊天（支持流式输出）"""
        
        logger.info(f"Chat started, streaming={self.streaming}")
        
        if prompt:
            self.message.append({"role": "user", "content": prompt})
        
        if self.streaming:
            return await self._chat_streaming(stream_callback)
        else:
            return await self._chat_sync()
    
    async def _chat_streaming(self, stream_callback=None):
        """流式聊天"""
        stream = self.llm.chat.completions.create(
            model=self.model,
            messages=self.message,
            tools=self.getToolsDefinition(),
            stream=True
        )
        
        content = ""
        toolCalls = []
        
        #print("\n🤖 Agent: ", end="", flush=True)
        
        for chunk in stream:
            delta = chunk.choices[0].delta
            
            if delta.content:
                content_chunk = delta.content if delta.content else ""
                content += content_chunk
                print(content_chunk, end="", flush=True)  # 实时打印
                
                if stream_callback:
                    await stream_callback(content_chunk)
            
            if delta.tool_calls:
                for toolCallChunk in delta.tool_calls:
                    if len(toolCalls) <= toolCallChunk.index:
                        toolCalls.append({
                            "id": "",
                            "function": {"name": "", "arguments": ""}
                        })
                    
                    currentCall = toolCalls[toolCallChunk.index]
                    
                    if toolCallChunk.id:
                        currentCall["id"] += toolCallChunk.id
                    if toolCallChunk.function.name:
                        currentCall["function"]["name"] += toolCallChunk.function.name
                    if toolCallChunk.function.arguments:
                        currentCall["function"]["arguments"] += toolCallChunk.function.arguments
        
        #print()  # 换行
        
        # 保存助手消息
        assistant_message = {"role": "assistant", "content": content}
        if toolCalls:
            assistant_message["tool_calls"] = [
                {"id": call["id"], "type": "function", "function": call["function"]}
                for call in toolCalls
            ]
        
        self.message.append(assistant_message)
        
        return {"content": content, "toolCalls": toolCalls}
    
    async def _chat_sync(self):
        """同步聊天"""
        response = self.llm.chat.completions.create(
            model=self.model,
            messages=self.message,
            tools=self.getToolsDefinition(),
            stream=False
        )
        
        message = response.choices[0].message
        content = message.content or ""
        toolCalls = []
        
        if message.tool_calls:
            for tool_call in message.tool_calls:
                toolCalls.append({
                    "id": tool_call.id,
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments
                    }
                })
        
        self.message.append({
            "role": "assistant",
            "content": content,
            "tool_calls": [{"id": tc["id"], "type": "function", "function": tc["function"]} for tc in toolCalls] if toolCalls else None
        })
        
        return {"content": content, "toolCalls": toolCalls}
    
    def appendToolResult(self, toolCallId: str, toolOutput: str):
        """添加工具结果"""
        self.message.append({
            "role": "tool",
            "content": toolOutput,
            "tool_call_id": toolCallId
        })
    
    def getToolsDefinition(self):
        """获取工具定义"""
        if not self.tools:
            return None
        
        return [{
            "type": "function",
            "function": {
                "name": tool['name'],
                "description": tool['description'],
                "parameters": tool['inputSchema']
            }
        } for tool in self.tools]
    
    def clear_history(self):
        """清空历史"""
        self.message = []
        if self.system_prompt:
            self.message.append({"role": "system", "content": self.system_prompt})
        if self.context:
            self.message.append({"role": "system", "content": f"相关上下文信息：\n{self.context}"})
    
    def save_history(self, filepath: str):
        """保存历史到文件"""
        import json
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.message, f, ensure_ascii=False, indent=2)
    
    def load_history(self, filepath: str):
        """从文件加载历史"""
        import json
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                self.message = json.load(f)
            return True
        except Exception as e:
            logger.warning(f"Failed to load history: {e}")
            return False

