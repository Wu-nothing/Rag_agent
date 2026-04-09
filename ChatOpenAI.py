"""
ChatOpenAI.py - OpenAI API 封装（支持流式输出、历史持久化和自动摘要）
"""

import openai
import json
import os
import asyncio
from typing import Optional, List, Dict, Any
from config import Config
from logger import logger


class ChatOpenAI:
    """聊天客户端（支持流式输出、历史摘要压缩）"""
    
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
        
        # 自动摘要相关
        self._is_summarizing = False
        self.summary_threshold = getattr(Config, 'SUMMARY_THRESHOLD', 20)
        self.summary_keep_recent = getattr(Config, 'SUMMARY_KEEP_RECENT', 6)
        self.summary_model = getattr(Config, 'SUMMARY_MODEL', model_name)
        self.summary_max_tokens = getattr(Config, 'SUMMARY_MAX_TOKENS', 500)
        self.summary_temperature = getattr(Config, 'SUMMARY_TEMPERATURE', 0.5)
        self.enable_auto_summary = getattr(Config, 'ENABLE_AUTO_SUMMARY', True)
    
    async def chat(self, prompt: str = None, stream_callback=None):
        """执行聊天（支持流式输出）"""
        
        logger.info(f"Chat started, streaming={self.streaming}")
        
        if prompt:
            self.message.append({"role": "user", "content": prompt})
        
        if self.streaming:
            result = await self._chat_streaming(stream_callback)
        else:
            result = await self._chat_sync()
        
        # 在对话完成后检查是否需要摘要（避免在摘要过程中再次触发）
        if self.enable_auto_summary and not self._is_summarizing and self._should_summarize():
            await self._summarize_history()
        
        return result
    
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
    
    # ========== 自动摘要相关方法 ==========
    
    def _should_summarize(self):
        """判断是否需要摘要（基于消息条数）"""
        # 不计系统消息，但这里简单按总条数判断
        # 如果需要更精确，可以排除 role=system 的消息
        return len(self.message) > self.summary_threshold
    
    async def _summarize_history(self):
        """将早期历史压缩为摘要，保留最近的消息"""
        if self._is_summarizing:
            return
        
        self._is_summarizing = True
        try:
            keep_count = self.summary_keep_recent
            if len(self.message) <= keep_count:
                return
            
            # 分离要摘要的消息和保留的消息
            to_summarize = self.message[:-keep_count]
            to_keep = self.message[-keep_count:]
            
            # 构建摘要提示
            summary_prompt = self._build_summary_prompt(to_summarize)
            
            # 调用 LLM 生成摘要
            summary_content = await self._call_summary_api(summary_prompt)
            if not summary_content:
                logger.warning("摘要生成失败，跳过摘要")
                return
            
            # 构建新的消息列表：摘要作为 system 消息放在开头，保留的消息不变
            summary_msg = {
                "role": "system",
                "content": f"【先前对话摘要】{summary_content}"
            }
            self.message = [summary_msg] + to_keep
            logger.info(f"已对历史进行摘要，原 {len(to_summarize)} 条消息压缩为1条摘要，当前共 {len(self.message)} 条消息")
        
        except Exception as e:
            logger.error(f"摘要过程中发生异常: {e}")
        finally:
            self._is_summarizing = False
    
    def _build_summary_prompt(self, messages: List[Dict]) -> str:
        """构建摘要提示词"""
        prompt = "请将以下对话历史总结为一段简短的摘要，保留关键信息（如用户意图、已执行的操作、重要结论等），使用中文，不超过200字：\n\n"
        for msg in messages:
            role = msg['role']
            content = msg.get('content', '')
            if role == 'user':
                prompt += f"用户: {content}\n"
            elif role == 'assistant':
                prompt += f"助手: {content}\n"
            elif role == 'tool':
                # 工具结果可能很长，截取前500字符
                tool_content = content[:500] + ('...' if len(content) > 500 else '')
                prompt += f"工具结果: {tool_content}\n"
            elif role == 'system':
                # 系统消息一般不需要摘要，但保留关键信息
                if content and not content.startswith("【先前对话摘要】"):
                    prompt += f"系统: {content}\n"
        prompt += "\n请用中文总结，不超过200字。"
        return prompt
    
    async def _call_summary_api(self, prompt: str) -> str:
        """异步调用 LLM 生成摘要（同步调用包装为异步）"""
        # 使用独立的客户端，避免影响主对话的配置
        # 注意：这里使用同步调用，通过 asyncio.to_thread 放入线程池
        def sync_summary():
            try:
                # 临时创建客户端，避免复用主客户端的消息历史
                client = openai.OpenAI(
                    api_key=Config.API_KEY,
                    base_url=Config.BASE_URL
                )
                response = client.chat.completions.create(
                    model=self.summary_model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=self.summary_max_tokens,
                    temperature=self.summary_temperature
                )
                return response.choices[0].message.content or ""
            except Exception as e:
                logger.error(f"调用摘要 API 失败: {e}")
                return ""
        
        # 在后台线程中运行同步调用
        return await asyncio.to_thread(sync_summary)

        