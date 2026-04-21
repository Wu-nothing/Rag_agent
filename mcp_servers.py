import os

# 项目根目录（基于当前文件位置）
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

MCP_SERVERS = [
    # {
    #     "name": "fetch",
    #     "command": "uvx",
    #     "args": ['--quiet', 'mcp-server-fetch']
    # },
    {
        "name": "file",
        "command": "npx",
        "args": ['--yes', '--quiet', '@modelcontextprotocol/server-filesystem', CURRENT_DIR]
    }
]