"""The ports a machine's engines answer on: one table, a fixed band per engine (D214 (5)).

An agent that runs several engines (`engines:` in its settings) shares the machine's ports between
them. Each engine has a band of its own; one named under `engines:` with no `engine_url` answers on
its band's first port, and the servers it starts above its own port — an Ollama server per card
(D190), vLLM's process per model behind its router (D96) — land in the same band, never in another
engine's. A port the machine's owner wrote for an engine is the owner's, and kept wherever it is;
it is only refused where it would collide (`collisions`).

An agent of today's shape (`engine:`, one engine) uses no band: its engine's address is what it
always was.
"""

from __future__ import annotations

from typing import Mapping, Optional
from urllib.parse import urlsplit

#: How many ports each engine's band holds: its own, and the servers it may start above it.
BAND_WIDTH = 100

#: Each engine's band, by its first port. Ollama's begins at Ollama's own port, so clients that
#: assume it find the engine there; the others sit together, clear of the pool's and the agent's
#: own defaults (8080, 8081, 8095) and of every engine's address in an agent of today's shape.
BANDS: dict[str, int] = {
    "ollama": 11434,
    "vllm": 18000,
    "whisper-cpp": 18100,
    "onnx": 18200,
    "container": 18300,
    "pytorch": 18400,
}


def band(engine: str) -> range:
    """The ports `engine` may take on a machine whose agent runs several engines."""
    start = BANDS[engine]
    return range(start, start + BAND_WIDTH)


def default_url(engine: str) -> str:
    """Where an engine named under `engines:` answers when its entry names no `engine_url`."""
    return f"http://127.0.0.1:{BANDS[engine]}"


def band_holding(port: int) -> Optional[str]:
    """The engine whose band holds `port`, or None."""
    return next((name for name in BANDS if port in band(name)), None)


def _loopback_port(url: str) -> Optional[int]:
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    if parts.hostname not in ("127.0.0.1", "localhost", "::1"):
        return None  # another machine's port is not this machine's to share
    return port


def collisions(engine_urls: Mapping[str, str], agent_port: Optional[int]) -> list[str]:
    """What is wrong with the ports of an agent's engines, by `engine_urls` (engine → its address),
    beside the agent's own listener on `agent_port` — one sentence each, none where they hold:

    - two engines on one port;
    - an engine on the agent's own port;
    - an engine on a port in another of this agent's engines' bands, where that engine's servers go;
    - the agent's own port in the band of an engine it runs.

    Only addresses on this machine's loopback are counted: another machine's ports are not shared."""
    problems: list[str] = []
    taken: dict[int, str] = {}
    for name, url in engine_urls.items():
        port = _loopback_port(url)
        if port is None:
            continue
        if port in taken:
            problems.append(f"{taken[port]} and {name} both answer on port {port}")
            continue
        taken[port] = name
        if agent_port is not None and port == agent_port:
            problems.append(f"{name} answers on port {port}, which is this agent's own")
        holder = band_holding(port)
        if holder is not None and holder != name and holder in engine_urls:
            first = band(holder)
            problems.append(
                f"{name} answers on port {port}, in {holder}'s band ({first.start}–{first.stop - 1}), "
                f"where {holder}'s servers go"
            )
    if agent_port is not None:
        holder = band_holding(agent_port)
        if holder is not None and holder in engine_urls:
            first = band(holder)
            problems.append(
                f"this agent listens on port {agent_port}, in {holder}'s band ({first.start}–{first.stop - 1}), "
                f"where {holder}'s servers go"
            )
    return problems
