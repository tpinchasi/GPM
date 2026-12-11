"""gpm-mcp: a GPM pool's abilities as MCP tools, for any MCP client, over stdio (S28)."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("gpm-mcp")
except PackageNotFoundError:  # run from a source tree that was never installed
    __version__ = "0.0.0"
