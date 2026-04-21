# RAG Agent - 智能检索增强生成代理

基于 MCP（Model Context Protocol）和 RAG 技术构建的智能 Agent 系统，支持多轮对话、外部工具调用、知识库检索和流式输出。  
**最新特性**：父子索引、增量同步、多格式文档加载（含 CSV 价格表）、自动摘要。

---

## ✨ 功能特性

- **RAG 检索增强生成**  
  使用 ChromaDB 向量数据库 + BAAI/bge-m3 嵌入模型，支持文档索引、相似度检索、重排序（Reranker）和相似度阈值过滤。  
  - 父子索引：检索时返回完整父文档（如整个段落或章节），避免信息断裂。  
  - 增量同步：自动检测 `knowledge/` 目录下文件的增删改，只重新索引变化的部分，无需手动重建。  
- **MCP 工具集成**  
  通过 MCP 协议集成外部工具（文件系统读写、网页抓取等），Agent 可动态调用工具完成复杂任务。  
- **多轮对话与自动摘要**  
  支持长对话历史自动摘要压缩，突破上下文 token 限制；对话历史可保存/加载。  
- **流式输出**  
  实时展示 Agent 思考过程和回答，提升交互体验。  
- **Web 交互界面**  
  基于 FastAPI 构建的 Web UI，支持流式聊天、知识库管理。  
- **命令行交互模式**  
  提供友好的 CLI 交互界面，支持会话管理、文档热更新、强制重建等命令。  
- **多格式文档支持**  
  支持 `.txt`、`.md`、`.pdf`、`.docx`、`.xlsx`、`.pptx`、`.html`、`.csv` 等文件类型，自动提取文本并切分。

---

## 🛠 技术栈

| 组件            | 技术                                                         |
| --------------- | ------------------------------------------------------------ |
| 核心框架        | Python 3.12+、asyncio                                        |
| Agent 协议      | MCP (Model Context Protocol)                                 |
| 大模型 API      | OpenAI 兼容 API（支持硅基流动、DeepSeek、Qwen 等）           |
| 向量数据库      | ChromaDB（持久化到磁盘）                                     |
| 嵌入模型        | BAAI/bge-m3（通过硅基流动 API 调用）                         |
| 重排序模型      | BAAI/bge-reranker-v2-m3                                      |
| Web 框架        | FastAPI + Uvicorn                                            |
| 前端            | 原生 HTML/JS + SSE 流式通信                                  |
| 文档解析        | pypdf, python-docx, pandas, openpyxl, python-pptx, beautifulsoup4 |

---

## 📦 安装与配置

### 1. 环境要求

- Python 3.12 或更高版本
- [uv](https://docs.astral.sh/uv/) 包管理器（推荐）或 pip

### 2. 安装依赖

使用 uv（推荐）：
```bash
uv sync
```

或使用 pip：
```bash
pip install -e .
```

### 3. 配置环境变量

复制 `.env.example` 为 `.env`，并填写必要信息：
```bash
cp .env.example .env
```

编辑 `.env` 文件（以硅基流动为例）：
```ini
# LLM API 配置
API_KEY=your_siliconflow_api_key
BASE_URL=https://api.siliconflow.cn/v1
LLM_MODEL=deepseek-ai/DeepSeek-V3

# 嵌入模型 API 密钥（硅基流动）
SILICON_KEY=your_siliconflow_api_key
EMBEDDING_MODEL=BAAI/bge-m3

# 重排序配置（可选）
RERANK_ENABLED=true
RERANK_MODEL=BAAI/bge-reranker-v2-m3
RERANK_API_URL=https://api.siliconflow.cn/v1/rerank
```

### 4. 准备知识库文档

将需要索引的文档放入 `knowledge/` 目录下。支持格式：`.txt`, `.md`, `.pdf`, `.docx`, `.xlsx`, `.pptx`, `.html`, `.csv`。  
程序启动时会自动扫描并构建向量索引，后续增删改文件会自动增量同步。

---

## 🚀 使用方法

### 命令行交互模式（默认）

```bash
python main.py
# 或指定模式
python main.py --mode interactive
```

**命令说明**：

| 命令              | 功能                     |
| ----------------- | ------------------------ |
| `/quit` `/exit`   | 退出程序                 |
| `/clear`          | 清空当前对话历史         |
| `/reload`         | 强制全量重建知识库       |
| `/save`           | 保存当前会话到文件       |
| `/load`           | 加载上次保存的会话       |
| `/help`           | 显示帮助信息             |

### 单次执行模式

```bash
python main.py --mode single
```

### 启动 Web UI

```bash
python web_app.py
```

然后访问 `http://localhost:8000` 即可使用 Web 交互界面。

Web 端点：
- `GET /` - 聊天界面
- `POST /chat/stream` - 流式聊天 API
- `GET /test` - 测试服务是否正常
- `GET /test-stream` - 测试流式响应

---

## 📁 项目结构

```
.
├── Agent.py                 # Agent 核心类（工具调用、异步初始化）
├── ChatOpenAI.py            # LLM 封装（流式、自动摘要）
├── config.py                # 全局配置管理
├── EmbeddingRetriver.py     # 检索器（ChromaDB + 重排序 + 父子索引）
├── VectorStore.py           # ChromaDB 向量存储封装（支持分批添加）
├── Reranker.py              # 重排序模块（硅基流动 API）
├── MCPClient.py             # MCP 协议客户端
├── mcp_servers.py           # MCP 服务器配置（文件系统、fetch）
├── text_splitter.py         # 文档切分（父子索引、递归切分、重叠）
├── document_loader.py       # 多格式文档文本提取器
├── logger.py                # 日志配置
├── logTitle.py              # 控制台标题打印
├── main.py                  # 主入口（CLI 交互/单次）
├── web_app.py               # FastAPI Web 服务
├── knowledge/               # 知识库文档存放目录
├── .cache/                  # 缓存目录
│   ├── chromadb/            # ChromaDB 向量数据库持久化
│   ├── file_manifest.json   # 文件清单（用于增量同步）
│   ├── conversation_history.json  # 对话历史
│   └── agent_*.log          # 运行日志
└── templates/
    └── index.html           # Web UI 前端页面
```

---

## 🔧 核心模块说明

### Agent（Agent.py）
- 管理多个 MCP 客户端，建立工具名到客户端的映射表（O(1) 查找）。
- 支持异步初始化和优雅关闭。
- 处理工具调用循环，自动将结果返回给 LLM。

### ChatOpenAI（ChatOpenAI.py）
- 封装 OpenAI 兼容 API，支持流式输出。
- 自动摘要：当消息条数超过阈值（默认 20）时，调用 LLM 将早期历史压缩为摘要，保留最近 6 条消息。
- 支持历史保存/加载。

### EmbeddingRetriever（EmbeddingRetriver.py）
- 使用 ChromaDB 持久化向量存储。
- 支持父子索引：检索时返回父文档内容，自动去重（相同父文档只返回一次，取最高分）。
- 检索流程：向量检索候选 → 去重 → 排序 → 重排序（可选）。

### VectorStore（VectorStore.py）
- 基于 ChromaDB `PersistentClient`，数据自动保存到磁盘。
- 使用硅基流动 API 进行文本嵌入（无需本地下载模型）。
- 支持相似度分数返回（距离转余弦相似度）。
- 批量添加时自动分片（每批 64 条，避免 API 限制）。

### text_splitter（text_splitter.py）
- 通用切分：先按双换行、单换行、句子分割为父块，再递归切分为子块。
- 支持重叠（overlap），减少边界信息丢失。
- 每个子片段的 metadata 中冗余存储父块内容，便于检索后直接返回父文档。

### document_loader（document_loader.py）
- 根据文件扩展名自动提取纯文本，支持 `.txt`, `.md`, `.pdf`, `.docx`, `.xlsx`, `.pptx`, `.html`, `.csv`。
- CSV 文件每行转换为自然语言句子（如“党参统货产自甘肃，价格为80元每公斤，走势平”）。

### 增量同步（main.py）
- 维护 `.cache/file_manifest.json`，记录每个文件的修改时间和大小。
- 启动时自动检测 `knowledge/` 目录的变化，只对新增、修改、删除的文件进行增量索引。
- 支持 `/reload` 命令强制全量重建。

---

## ⚙️ 配置参数（config.py）

| 参数                    | 默认值                              | 说明                         |
| ----------------------- | ----------------------------------- | ---------------------------- |
| `EMBEDDING_MODEL`       | `BAAI/bge-m3`                       | 嵌入模型                     |
| `LLM_MODEL`             | `deepseek-ai/DeepSeek-V3`           | 对话模型                     |
| `TOP_K`                 | `2`                                 | 最终返回文档数               |
| `CANDIDATE_MULTIPLIER`  | `2`                                 | 候选倍数                     |
| `RERANK_ENABLED`        | `True`                              | 是否启用重排序               |
| `ENABLE_AUTO_SUMMARY`   | `True`                              | 是否启用自动摘要             |
| `SUMMARY_THRESHOLD`     | `20`                                | 触发摘要的消息条数           |
| `SUMMARY_KEEP_RECENT`   | `6`                                 | 摘要后保留的最近消息数       |

---

## ❓ 常见问题

**Q: 启动时提示 `API_KEY` 未设置？**  
A: 请确保 `.env` 文件存在且已正确填写 `API_KEY`。

**Q: ChromaDB 报错 `sqlite3` 版本过低？**  
A: 升级 `sqlite3` 或使用 `pysqlite3-binary`，并在 `VectorStore.py` 开头添加：
```python
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
```

**Q: 重排序 API 调用失败？**  
A: 检查 `SILICON_KEY` 是否正确，或设置 `RERANK_ENABLED=False` 禁用重排序。

**Q: 如何清空向量数据库并重建？**  
A: 执行 `/reload` 命令（CLI）或删除 `.cache/chromadb` 目录后重启。

**Q: 为什么提问“党参价格”没有从知识库检索？**  
A: 可能原因：1) 知识库中无相关文档；2) 相似度阈值 `SIM_THRESHOLD` 过高（可在 `main.py` 中调低）；3) CSV 文件未正确放入 `knowledge/` 目录。

**Q: MCP 服务器启动时报错 `Failed to parse JSONRPC message`？**  
A: 这是 npm/uvx 输出非 JSON 信息导致的，已在 `MCPClient.py` 中通过环境变量抑制。如果仍有问题，可暂时禁用 `fetch` 服务器（注释 `mcp_servers.py` 中的对应条目）。

**Q: Web UI 多用户对话相互干扰？**  
A: 当前版本为演示用途，使用全局单例 Agent。生产环境需实现会话管理（基于 session ID 创建独立 Agent 实例）。

---

## 📄 许可证

本项目仅供学习研究使用。如需商业使用，请自行评估并遵守第三方 API 的使用条款。

---

## 🙏 致谢

- [MCP (Model Context Protocol)](https://modelcontextprotocol.io/)
- [ChromaDB](https://www.trychroma.com/)
- [硅基流动](https://siliconflow.cn/) 提供嵌入和重排序 API

---

**Enjoy building your own RAG Agent! 🚀**