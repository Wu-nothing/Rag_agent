"""
text_splitter.py - 通用文档切分，支持父子索引
"""

import tiktoken
import re
from typing import List, Tuple, Dict, Any

ENCODER = tiktoken.get_encoding("cl100k_base")
DEFAULT_MAX_TOKENS = 700      # 每个子片段最大 token 数
DEFAULT_OVERLAP_TOKENS = 50   # 重叠 token 数


def split_document(
    text: str,
    file_name: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    overlap: int = DEFAULT_OVERLAP_TOKENS
) -> List[Tuple[str, Dict[str, Any]]]:
    """
    通用切分：先划分为父块（段落/章节），再递归切分为子块
    返回 (chunk_text, metadata)
    metadata 包含 parent_id, parent_content, source, chunk_index, total_chunks
    """
    if not text or not text.strip():
        return []
    
    # 1. 将整个文档划分为父块（按自然语义边界）
    parent_blocks = _split_into_parent_blocks(text)
    
    children = []
    for parent_idx, parent_text in enumerate(parent_blocks):
        if not parent_text.strip():
            continue
        parent_id = f"{file_name}:parent_{parent_idx}"
        # 2. 对父块递归切分为子块
        sub_chunks = _recursive_split(parent_text, max_tokens, overlap)
        for sub_idx, chunk in enumerate(sub_chunks):
            metadata = {
                "source": file_name,
                "parent_id": parent_id,
                "parent_content": parent_text,   # 冗余存储父块内容
                "chunk_index": sub_idx,
                "total_chunks": len(sub_chunks)
            }
            children.append((chunk, metadata))
    return children


def _split_into_parent_blocks(text: str) -> List[str]:
    """
    将文本划分为父块（语义单元），优先级：
    1. 双换行（段落）
    2. 单换行（如果段落过大）
    3. 按句子分割（作为后备）
    """
    # 首先按双换行切分
    blocks = [p.strip() for p in text.split('\n\n') if p.strip()]
    if len(blocks) > 1:
        return blocks
    
    # 如果没有双换行，按单换行切分
    blocks = [p.strip() for p in text.split('\n') if p.strip()]
    if len(blocks) > 1:
        return blocks
    
    # 最后按句子切分（中文句号、问号、感叹号，英文句点等）
    sentence_end = re.compile(r'(?<=[。！？.!?])\s*')
    blocks = [s.strip() for s in sentence_end.split(text) if s.strip()]
    return blocks if blocks else [text]


def _recursive_split(text: str, max_tokens: int, overlap: int) -> List[str]:
    """递归切分，保证每个 chunk token 数不超过 max_tokens，并添加重叠"""
    tokens = ENCODER.encode(text)
    if len(tokens) <= max_tokens:
        return [text]
    
    # 按分隔符优先级切分
    separators = ["\n\n", "\n", "。", "！", "？", "；", "，", "、", " ", ""]
    parts = []
    for sep in separators:
        if sep == "":
            # 硬切分
            parts = [text[i:i+max_tokens] for i in range(0, len(text), max_tokens)]
            break
        if sep in text:
            parts = text.split(sep)
            # 合并短部分，避免过多碎片
            merged = []
            current = ""
            for part in parts:
                if not part.strip():
                    continue
                candidate = current + (sep if current else "") + part
                if len(ENCODER.encode(candidate)) <= max_tokens:
                    current = candidate
                else:
                    if current:
                        merged.append(current)
                    current = part
            if current:
                merged.append(current)
            parts = merged
            break
    else:
        parts = [text]
    
    # 递归处理超长部分
    result = []
    for part in parts:
        if len(ENCODER.encode(part)) > max_tokens:
            result.extend(_recursive_split(part, max_tokens, overlap))
        else:
            result.append(part)
    
    # 添加重叠（在相邻块之间）
    if overlap > 0 and len(result) > 1:
        overlapped = []
        prev_chunk = ""
        for chunk in result:
            new_chunk = chunk
            if prev_chunk:
                # 取上一个 chunk 末尾的 overlap token
                prev_tokens = ENCODER.encode(prev_chunk)
                overlap_tokens = prev_tokens[-overlap:] if len(prev_tokens) > overlap else prev_tokens
                overlap_text = ENCODER.decode(overlap_tokens)
                new_chunk = overlap_text + "\n" + chunk
            overlapped.append(new_chunk)
            prev_chunk = chunk
        result = overlapped
    
    return result