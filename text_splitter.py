import re
import tiktoken

# 初始化编码器（使用 cl100k_base，适用于 OpenAI 嵌入模型）
ENCODER = tiktoken.get_encoding("cl100k_base")
MAX_TOKENS = 7000   # 留一些余量，实际 API 限制是 8192

def truncate_by_tokens(text: str, max_tokens: int = MAX_TOKENS):
    """如果文本 token 数超过限制，按句子切分（中文句号、感叹号等）"""
    tokens = ENCODER.encode(text)
    if len(tokens) <= max_tokens:
        return [text]
    # 按句子分隔符拆分
    sentences = re.split(r'([。！？；])', text)
    # 合并句子，使每个 chunk 不超过 max_tokens
    chunks = []
    current = ""
    for i in range(0, len(sentences), 2):
        sent = sentences[i]
        punct = sentences[i+1] if i+1 < len(sentences) else ""
        sentence = sent + punct
        if len(ENCODER.encode(current + sentence)) <= max_tokens:
            current += sentence
        else:
            if current:
                chunks.append(current.strip())
            current = sentence
    if current:
        chunks.append(current.strip())
    return chunks

def split_daodejing(text: str, file_name: str = "道德经"):
    """
    按章节切分《道德经》，并确保每个 chunk token 数不超过限制
    """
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

        # 检查 token 数
        if len(ENCODER.encode(part)) > MAX_TOKENS:
            # 罕见情况：某章太长，按句子进一步拆分
            sub_chunks = truncate_by_tokens(part, MAX_TOKENS)
            for i, sub in enumerate(sub_chunks):
                metadata = {
                    "source": file_name,
                    "chapter": f"{chapter}_part{i+1}",
                    "type": "daodejing"
                }
                chunks.append((sub, metadata))
        else:
            metadata = {
                "source": file_name,
                "chapter": chapter,
                "type": "daodejing"
            }
            chunks.append((part, metadata))

    return chunks

def split_general(text: str, max_chars: int = 500, overlap: int = 50):
    """
    通用切分：优先按段落，如果段落本身超过 max_chars，则按句子进一步拆分，
    最后确保每个 chunk 的 token 数不超过 MAX_TOKENS
    """
    paragraphs = text.split('\n\n')
    final_chunks = []

    for para in paragraphs:
        if not para.strip():
            continue
        # 如果段落长度小于 max_chars，作为候选块
        if len(para) <= max_chars:
            final_chunks.append((para.strip(), {}))
        else:
            # 长段落按句子切分
            sub_paras = truncate_by_tokens(para, MAX_TOKENS)
            for sub in sub_paras:
                final_chunks.append((sub.strip(), {}))

    # 合并小的相邻块（可选，避免太多碎片）
    merged = []
    current = ""
    for chunk, _ in final_chunks:
        if len(current) + len(chunk) <= max_chars:
            current += chunk + "\n\n"
        else:
            if current:
                merged.append((current.strip(), {}))
            current = chunk + "\n\n"
    if current:
        merged.append((current.strip(), {}))

    return merged