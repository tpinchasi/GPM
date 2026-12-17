"""A standard-library HTTP server run on a thread for a test."""

from __future__ import annotations

import socketserver
import threading

#: How often `serve_forever` looks for `shutdown()`. The library's default, 0.5 s, is what every
#: test that stops its server would otherwise wait out.
POLL_INTERVAL_S = 0.05


def serve_in_thread(server: socketserver.BaseServer) -> threading.Thread:
    """`server.serve_forever()` on a daemon thread, stopping promptly when `shutdown()` is called."""
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": POLL_INTERVAL_S},
                              daemon=True)
    thread.start()
    return thread
