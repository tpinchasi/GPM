"""`gpm-mcp`: started by an MCP client as a child process, spoken to over stdin and stdout alone.

It opens no listener of any kind. Its settings come from its environment (docs/spec/mcp-server.md
§2); its log is stderr, one line a call; stdout carries protocol messages and nothing else.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional, Sequence

from . import __version__
from .settings import RETIRED, Settings, SettingsError


def _log_to_stderr() -> None:
    """Stderr only, and only this server's lines and warnings: the HTTP client's own lines (each
    request's address) and the MCP SDK's are kept out — one line a call."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s gpm-mcp %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.WARNING)
    logging.getLogger("gpm_mcp").setLevel(logging.INFO)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args in (["--version"], ["-V"]):
        print(f"gpm-mcp {__version__}")
        return 0
    if args:
        print("gpm-mcp takes no arguments: an MCP client starts it, and its settings are read from its "
              "environment (GPM_URL, GPM_API_KEY or GPM_API_KEY_FILE, GPM_MCP_*). --version says its version.",
              file=sys.stderr)
        return 2
    _log_to_stderr()
    try:
        settings = Settings.from_env(os.environ)
    except SettingsError as exc:
        print(f"gpm-mcp: not started: {exc}", file=sys.stderr)
        return 2
    retired = [name for name in RETIRED if os.environ.get(name)]
    if retired:
        logging.getLogger("gpm_mcp").warning(
            f"{', '.join(retired)} {'is' if len(retired) == 1 else 'are'} no longer read: the pool's operator chooses "
            "the model for each operation (pool.best), and this server uses it")

    from .server import build_server

    build_server(settings).run("stdio")
    return 0
