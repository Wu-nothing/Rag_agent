以下是根据您的 RAG Agent 项目代码编写的 `README.md` 帮助文档，涵盖了项目简介、功能特性、安装配置、使用说明、项目结构等内容。

```markdown
# RAG Agent - 智能检索增强生成代理

基于 MCP（Model Context Protocol）和 RAG 技术构建的智能 Agent 系统，支持多轮对话、外部工具调用、知识库检索和流式输出。

## 功能特性

- **RAG 检索增强生成**：使用 ChromaDB 向量数据库 + BAAI/bge-m3 嵌入模型，支持文档索引、相似度检索、重排序（Reranker）和相似度阈值过滤。
- **MCP 工具集成**：通过 MCP 协议集成外部工具（如文件系统、网页抓取等），Agent 可动态调用工具完成复杂任务。
- **多轮对话与自动摘要**：支持长对话历史自动摘要压缩，突破上下文 token 限制；对话历史可保存/加载。
- **流式输出**：实时展示 Agent 思考链和工具调用过程，提升交互体验。
- **Web 交互界面**：基于 FastAPI 构建的 Web UI，支持流式聊天、知识库管理。
- **命令行交互模式**：提供友好的 CLI 交互界面，支持会话管理、文档热更新等。

## 技术栈

| 组件            | 技术                                                         |
| --------------- | ------------------------------------------------------------ |
| 核心框架        | Python 3.12+、asyncio                                        |
| Agent 协议      | MCP (Model Context Protocol)                                 |
| 大模型 API      | OpenAI 兼容 API（支持硅基流动、Qwen 等）                     |
| 向量数据库      | ChromaDB                                                     |
| 嵌入模型        | BAAI/bge-m3（可通过硅基流动 API 调用）                       |
| 重排序模型      | BAAI/bge-reranker-v2-m3                                      |
| Web 框架        | FastAPI + Uvicorn                                            |
| 前端            | 原生 HTML/JS + SSE 流式通信                                  |

## 安装与配置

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

编辑 `.env` 文件：

```ini
# LLM API 配置（硅基流动示例）
API_KEY=your_siliconflow_api_key
BASE_URL=https://api.siliconflow.cn/v1
LLM_MODEL=Qwen/Qwen2.5-7B-Instruct

# 嵌入模型 API 密钥（硅基流动）
SILICON_KEY=your_siliconflow_api_key
EMBEDDING_MODEL=BAAI/bge-m3

# 重排序配置（可选）
RERANK_ENABLED=true
RERANK_MODEL=BAAI/bge-reranker-v2-m3
RERANK_API_URL=https://api.siliconflow.cn/v1/rerank
```

### 4. 准备知识库文档

将需要索引的文档（支持 `.txt`、`.md`、`.rst`、`.json`）放入 `knowledge/` 目录下。程序启动时会自动向量化并存储到 ChromaDB 缓存中。

## 使用方法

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
| `/reload`         | 重新加载知识库文档       |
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

## 项目结构

```
.
├── Agent.py                 # Agent 核心类（工具调用、异步初始化）
├── ChatOpenAI.py            # LLM 封装（流式、自动摘要）
├── config.py                # 全局配置管理
├── EmbeddingRetriver.py     # 检索器（ChromaDB + 重排序）
├── VectorStore.py           # ChromaDB 向量存储封装
├── Reranker.py              # 重排序模块（硅基流动 API）
├── MCPClient.py             # MCP 协议客户端
├── mcp_servers.py           # MCP 服务器配置（文件系统、fetch）
├── text_splitter.py         # 文档切分工具（支持《道德经》等）
├── logger.py                # 日志配置
├── logTitle.py              # 控制台标题打印
├── main.py                  # 主入口（CLI 交互/单次）
├── web_app.py               # FastAPI Web 服务
├── knowledge/               # 知识库文档存放目录
├── .cache/                  # 缓存目录（ChromaDB、日志、会话）
│   ├── chromadb/            # 向量数据库持久化
│   ├── conversation_history.json  # 对话历史
│   └── agent_*.log          # 运行日志
└── templates/
    └── index.html           # Web UI 前端页面
```

## 核心模块说明

### Agent（Agent.py）

- 管理多个 MCP 客户端，建立工具名到客户端的映射表（O(1) 查找）
- 支持异步初始化和优雅关闭
- 处理工具调用循环，自动将结果返回给 LLM

### ChatOpenAI（ChatOpenAI.py）

- 封装 OpenAI 兼容 API，支持流式输出
- 自动摘要：当消息条数超过阈值（默认 20）时，调用 LLM 将早期历史压缩为摘要，保留最近 6 条消息
- 支持历史保存/加载

### EmbeddingRetriever（EmbeddingRetriver.py）

- 使用 ChromaDB 持久化向量存储
- 支持批量添加文档
- 检索时先获取候选（`TOP_K * CANDIDATE_MULTIPLIER`），若启用重排序则调用 Reranker 精排

### VectorStore（VectorStore.py）

- 基于 ChromaDB `PersistentClient`，数据自动保存到磁盘
- 使用硅基流动 API 进行文本嵌入（无需本地下载模型）
- 支持相似度分数返回（距离转余弦相似度）

### MCPClient（MCPClient.py）

- 通过 stdio 与 MCP 服务器通信（如 `mcp-server-fetch`、`@modelcontextprotocol/server-filesystem`）
- 获取工具列表并转换为 OpenAI 函数调用格式

## 配置参数（config.py）

| 参数                    | 默认值                              | 说明                         |
| ----------------------- | ----------------------------------- | ---------------------------- |
| `EMBEDDING_MODEL`       | `BAAI/bge-m3`                       | 嵌入模型                     |
| `LLM_MODEL`             | `Qwen/Qwen2.5-7B-Instruct`          | 对话模型                     |
| `TOP_K`                 | `2`                                 | 最终返回文档数               |
| `CANDIDATE_MULTIPLIER`  | `2`                                 | 候选倍数                     |
| `RERANK_ENABLED`        | `True`                              | 是否启用重排序               |
| `ENABLE_AUTO_SUMMARY`   | `True`                              | 是否启用自动摘要             |
| `SUMMARY_THRESHOLD`     | `20`                                | 触发摘要的消息条数           |
| `SUMMARY_KEEP_RECENT`   | `6`                                 | 摘要后保留的最近消息数       |

## 扩展开发

### 添加新的 MCP 服务器

在 `mcp_servers.py` 的 `MCP_SERVERS` 列表中添加配置：

```python
{
    "name": "my-server",
    "command": "uvx",
    "args": ["my-mcp-server"]
}
```

### 自定义文档切分

在 `text_splitter.py` 中添加新的切分函数，并在 `main.py` 的 `_index_knowledge` 中根据文件名调用。

### 更换嵌入/重排序模型

修改 `config.py` 中的 `EMBEDDING_MODEL`、`RERANK_MODEL` 和 `RERANK_API_URL` 即可。

## 常见问题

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

**Q: 如何清空向量数据库？**  
A: 删除 `.cache/chromadb` 目录，下次启动时会重新索引 `knowledge/` 下的文档。

## 许可证

本项目仅供学习研究使用。
```

您可以根据实际需求调整内容，例如添加具体的许可证、作者信息等。