import os

# 项目根目录（基于当前文件位置）
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

MCP_SERVERS = [
    {
        "name": "fetch",
        "command": "uvx",
        "args": ['mcp-server-fetch']
    },
    {
        "name": "file",
        "command": "npx",
        "args": ['-y', '@modelcontextprotocol/server-filesystem', CURRENT_DIR]
    }
]

