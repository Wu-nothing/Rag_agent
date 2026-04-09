import re
import tiktoken
from typing import List, Tuple, Optional, Callable, Dict, Any

# 初始化编码器（使用 cl100k_base，适用于 OpenAI 嵌入模型）
ENCODER = tiktoken.get_encoding("cl100k_base")
DEFAULT_MAX_TOKENS = 7000   # 留一些余量，实际 API 限制是 8192
DEFAULT_MAX_CHARS = 4000    # 字符数上限（备选）

def _split_by_separators(text: str, separators: List[str]) -> List[str]:
    """按多个分隔符分割文本，保留分隔符（用于句子边界）"""
    # 构造正则：匹配任意分隔符，并将分隔符保留在结果中
    pattern = '|'.join(re.escape(sep) for sep in separators)
    # 使用 split 保留分隔符
    parts = re.split(f'({pattern})', text)
    # 将分隔符合并到前一个片段
    merged = []
    for i in range(0, len(parts), 2):
        chunk = parts[i]
        if i + 1 < len(parts):
            chunk += parts[i + 1]
        merged.append(chunk)
    return merged

def _split_by_breakpoints(text: str, breakpoints: List[str]) -> List[str]:
    """按断点分割（如逗号、空格），不保留分隔符"""
    pattern = '|'.join(re.escape(bp) for bp in breakpoints)
    parts = re.split(pattern, text)
    return [p for p in parts if p.strip()]

def truncate_by_tokens(text: str, max_tokens: int = DEFAULT_MAX_TOKENS) -> List[str]:
    """
    如果文本 token 数超过限制，递归切分（优先按句子，再按子句，最后按字符）
    返回保证每个 chunk 不超过 max_tokens 的文本列表
    """
    tokens = ENCODER.encode(text)
    if len(tokens) <= max_tokens:
        return [text]

    # 1. 尝试按句子分隔符切分（中英文）
    sentence_seps = ['。', '！', '？', '；', '.', '!', '?', ';']
    sentences = _split_by_separators(text, sentence_seps)
    if len(sentences) > 1:
        chunks = []
        current = ""
        for sent in sentences:
            if len(ENCODER.encode(current + sent)) <= max_tokens:
                current += sent
            else:
                if current:
                    chunks.append(current.strip())
                # 如果单个句子就超过限制，递归处理
                if len(ENCODER.encode(sent)) > max_tokens:
                    chunks.extend(truncate_by_tokens(sent, max_tokens))
                else:
                    current = sent
        if current:
            chunks.append(current.strip())
        return chunks

    # 2. 按子句分隔符（逗号、分号等）切分
    clause_seps = ['，', '、', ',', ';', ' ']
    clauses = _split_by_breakpoints(text, clause_seps)
    if len(clauses) > 1:
        chunks = []
        current = ""
        for clause in clauses:
            if len(ENCODER.encode(current + clause)) <= max_tokens:
                current += clause
            else:
                if current:
                    chunks.append(current.strip())
                current = clause
        if current:
            chunks.append(current.strip())
        # 递归处理仍然超长的片段
        final = []
        for chunk in chunks:
            if len(ENCODER.encode(chunk)) > max_tokens:
                final.extend(truncate_by_tokens(chunk, max_tokens))
            else:
                final.append(chunk)
        return final

    # 3. 最后手段：按字符硬切分
    chars = list(text)
    chunks = []
    current = ""
    for ch in chars:
        if len(ENCODER.encode(current + ch)) <= max_tokens:
            current += ch
        else:
            if current:
                chunks.append(current)
            current = ch
    if current:
        chunks.append(current)
    return chunks

def split_text(
    text: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_chars: Optional[int] = None,
    overlap_tokens: int = 0,
    overlap_chars: int = 0,
    chapter_extractor: Optional[Callable[[str], Tuple[Optional[str], Optional[Dict[str, Any]]]]] = None
) -> List[Tuple[str, Dict[str, Any]]]:
    """
    通用文本切分函数
    :param text: 原始文本
    :param max_tokens: 每个 chunk 最大 token 数（优先级高于 max_chars）
    :param max_chars: 每个 chunk 最大字符数（如果未提供 max_tokens，则使用此值）
    :param overlap_tokens: 相邻 chunk 重叠的 token 数（仅当按 token 切分时生效）
    :param overlap_chars: 相邻 chunk 重叠的字符数（仅当按字符切分时生效）
    :param chapter_extractor: 可选的章节提取函数，接收一段文本，返回 (章节名, 元数据字典)
    :return: 列表，每个元素为 (chunk_text, metadata)
    """
    if max_tokens is None and max_chars is None:
        max_tokens = DEFAULT_MAX_TOKENS

    # 决定使用哪种上限
    use_tokens = max_tokens is not None
    limit = max_tokens if use_tokens else max_chars
    overlap = overlap_tokens if use_tokens else overlap_chars

    # 先按段落预分
    paragraphs = text.split('\n\n')
    raw_chunks = []
    for para in paragraphs:
        if not para.strip():
            continue
        if use_tokens:
            para_chunks = truncate_by_tokens(para, limit)
        else:
            # 按字符简单切分（不做递归句子切分）
            if len(para) <= limit:
                para_chunks = [para]
            else:
                # 粗略按字符切分
                para_chunks = [para[i:i+limit] for i in range(0, len(para), limit)]
        raw_chunks.extend(para_chunks)

    # 合并小 chunk 并添加重叠（可选）
    merged = []
    i = 0
    while i < len(raw_chunks):
        current = raw_chunks[i]
        # 尝试向后合并，直到超过限制
        while i+1 < len(raw_chunks):
            candidate = current + "\n\n" + raw_chunks[i+1]
            if use_tokens:
                if len(ENCODER.encode(candidate)) <= limit:
                    current = candidate
                    i += 1
                else:
                    break
            else:
                if len(candidate) <= limit:
                    current = candidate
                    i += 1
                else:
                    break
        merged.append(current)
        i += 1

    # 添加重叠（简单实现：从上一个 chunk 末尾取 overlap 内容拼接到下一个 chunk 开头）
    if overlap > 0:
        overlapped = []
        prev_chunk = ""
        for chunk in merged:
            new_chunk = chunk
            if prev_chunk:
                # 取上一个 chunk 末尾的 overlap 长度内容
                if use_tokens:
                    tokens = ENCODER.encode(prev_chunk)
                    overlap_tokens_text = ENCODER.decode(tokens[-overlap:]) if len(tokens) > overlap else prev_chunk
                else:
                    overlap_tokens_text = prev_chunk[-overlap:]
                new_chunk = overlap_tokens_text + "\n" + chunk
            overlapped.append(new_chunk)
            prev_chunk = chunk
        merged = overlapped

    # 提取章节元数据
    result = []
    for chunk in merged:
        metadata = {}
        if chapter_extractor:
            chapter, extra_meta = chapter_extractor(chunk)
            if chapter:
                metadata['chapter'] = chapter
            if extra_meta:
                metadata.update(extra_meta)
        result.append((chunk, metadata))
    return result

# 保留原有的道德经专用切分（内部调用通用函数，但保留特定元数据逻辑）
def split_daodejing(text: str, file_name: str = "道德经"):
    """按章节切分《道德经》"""
    # 先按 === 分割章节
    parts = re.split(r'={3,}', text)
    chunks = []

    for part in parts:
        part = part.strip()
        if not part:
            continue

        # 提取章号
        lines = part.split('\n')
        chapter = None
        for line in lines[:10]:
            match = re.match(r'^\s*([一二三四五六七八九十百]+章)', line)
            if match:
                chapter = match.group(1)
                break
        if chapter is None:
            continue

        # 定义章节提取函数（用于通用 split_text）
        def extractor(p: str):
            # 重新提取章号（实际上面已经提取了，但为了通用函数，再次提取）
            for ln in p.split('\n')[:10]:
                m = re.match(r'^\s*([一二三四五六七八九十百]+章)', ln)
                if m:
                    return m.group(1), {"source": file_name, "type": "daodejing"}
            return None, {}

        sub_chunks = split_text(part, chapter_extractor=extractor)
        for sub, meta in sub_chunks:
            # 如果通用切分没有提取到章号，使用外部提取的 chapter
            if 'chapter' not in meta:
                meta['chapter'] = chapter
                meta['source'] = file_name
                meta['type'] = 'daodejing'
            # 处理长章节拆分为多部分
            if '_part' not in meta['chapter']:
                # 如果该章节被拆分成多个 chunk，添加后缀
                pass  # 通用函数已经按顺序返回，我们需要区分多部分
            chunks.append((sub, meta))

    # 合并相同章节的多部分，添加序号后缀（简单处理：如果同一个章节出现多次，自动加 _part2 等）
    final = []
    chapter_count = {}
    for sub, meta in chunks:
        chap = meta.get('chapter')
        if chap:
            chapter_count[chap] = chapter_count.get(chap, 0) + 1
            if chapter_count[chap] > 1:
                meta['chapter'] = f"{chap}_part{chapter_count[chap]}"
        final.append((sub, meta))
    return final

def split_general(text: str, max_chars: int = 500, overlap: int = 50):
    """
    通用切分（兼容旧接口，但内部调用新的 split_text，使用字符限制）
    """
    result = split_text(text, max_tokens=None, max_chars=max_chars, overlap_chars=overlap)
    # 去掉元数据中的 chapter 字段（旧接口不返回）
    return [(chunk, {}) for chunk, _ in result]