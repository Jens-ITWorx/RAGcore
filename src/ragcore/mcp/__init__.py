"""Read-only MCP adapter over RAGCore's existing search/context/answers use cases."""

from ragcore.mcp.server import MCPDependencies, build_mcp_server

__all__ = ["MCPDependencies", "build_mcp_server"]
