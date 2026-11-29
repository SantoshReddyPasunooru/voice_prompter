"""Read-only MCP filesystem server, for folders wider than the current
project (e.g. "~/notes", "~/projects" set via voice_prompter.toml's
[context] extra_roots). Requires Node.js (npx) on PATH.

Tool names verified live against @modelcontextprotocol/server-filesystem
2.4.1 — the server also exposes write_file, append_file, edit_file,
create_directory, move_file, and copy_file, so tool_filter is what keeps
this read-only. Re-check these names if the server version changes.
"""

from __future__ import annotations

from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from mcp import StdioServerParameters

READ_ONLY_TOOL_NAMES = ("read_text_file", "list_directory", "directory_tree", "search_files")


def build_filesystem_mcp_toolset(allowed_roots: list[str]) -> McpToolset:
    """Builds a read-only McpToolset scoped to `allowed_roots`."""
    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command="npx",
                args=["-y", "@modelcontextprotocol/server-filesystem", *allowed_roots],
            ),
        ),
        tool_filter=list(READ_ONLY_TOOL_NAMES),
    )
