"""Putting the host agent on a machine the pool rents (D63, D72).

The pool created the host, so the pool configures it: it copies the packed agent over the SSH
connection it already needs for the dead-man timer, has the agent mint a key for that host
alone, starts it on the host's loopback, and reaches it through a second forward.

Three rules keep this off the list of ways to lose money:

1. **The dead-man timer stays independent.** It is armed by the start-up script, before any of
   this, and knows nothing about the agent.
2. **No agent is never fatal.** A host with no interpreter, or one where any step here fails,
   is prepared the way it was before and joins the pool; the reason is recorded.
3. **Nothing here blocks the model download**, which is the long pole in preparing a host.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import shlex
from pathlib import Path
from typing import Optional

log = logging.getLogger("gpm.hostagent")

#: Where the agent and its settings live on a rented host — beside the timer's own state.
REMOTE_DIR = "/var/run/gpm"
ARCHIVE = f"{REMOTE_DIR}/gpm-agent.pyz"
SETTINGS = f"{REMOTE_DIR}/agent.json"
HEARTBEAT = f"{REMOTE_DIR}/heartbeat"
ENGINE_RESTART = f"{REMOTE_DIR}/restart-engine.sh"
ENGINE_ENV = f"{REMOTE_DIR}/engine.env"
#: The hub's read-only token, for an agent that fetches a private hub file (D184): owner-only,
#: read into the agent's environment as it starts — never on its command line or in its settings.
HUB_ENV = f"{REMOTE_DIR}/hub.env"
#: The agent listens here, on the host's loopback only. Never exposed; the pool forwards to it.
AGENT_PORT = 8195
#: Where an engine the agent fetches for keeps its weights on a rented host (D97). On the
#: machine's own disk, deliberately not beside the agent: `/var/run` is commonly held in memory,
#: and twenty gigabytes of weights there would be twenty gigabytes the engine cannot use.
MODELS_DIR = "/opt/gpm/models"

#: What a terminal multiplexer says when a machine's login opened one for a command, which has no
#: terminal (D391): with a failure, the command did not run.
_LOGIN_WANTED_A_TERMINAL = "open terminal failed"

_KEY = re.compile(r"\b(gpmg_[0-9a-f]{64})\b")

#: The agent's own process, and nothing else on the machine. Anchored to an interpreter as the
#: first word: the shell that runs the install command carries the whole command in its own
#: command line — including the very `python3 … gpm-agent.pyz … serve` it is about to start —
#: and `pkill -f` on Linux matches that shell and kills it (found live: the install ended with
#: the provider's banner and nothing else, three times). Writing `[.]` protects only against
#: the pattern matching its own text; the anchor is what keeps it off the shell.
#:
#: And anchored to the agent's own form — `-c <settings> serve`, `serve` the last word — so the
#: other programs the same archive runs on the machine are never taken for it: the router in
#: front of one Ollama per card (`… gpm-agent.pyz proxy …`, D190) was killed by an earlier, looser
#: pattern on every reinstall, and nothing started it again.
AGENT_PROCESS = "^[^ ]*python3 [^ ]*gpm-agent[.]pyz -c [^ ]+ serve$"


@dataclasses.dataclass
class RentedAgent:
    """How the pool reaches the agent on a host it rents.

    Deliberately *not* an `AgentConfig`: that is the operator's file schema, where a key may
    only ever be named as an environment variable. This key was minted minutes ago on a machine
    the pool created, and lives in the supervisor's memory for as long as the host does.
    """

    url: str
    secret: str
    verify: bool = True
    #: Named for the message an agent client writes when a key is refused.
    bearer_env: str = "the key the pool installed on this host"
    manage_models: bool = True

    def key(self) -> Optional[str]:
        return self.secret


class AgentInstallFailed(Exception):
    """The host gets no agent. It still joins the pool. `agent_stopped`: an agent that was running
    there may be gone — the install got as far as stopping it; before that it runs on, its key good."""

    def __init__(self, message: str, *, agent_stopped: bool = False):
        super().__init__(message)
        self.agent_stopped = agent_stopped


class HostNotReachable(AgentInstallFailed):
    """SSH itself did not get through — a machine still starting, most often. Says nothing about
    what the machine has, so it is not a reason to stop trying."""


async def install(
    *,
    run,
    push,
    archive: Path,
    engine_port: int,
    engine: str = "ollama",
    agent_port: int = AGENT_PORT,
    models_path: Optional[str] = None,
    installs_engine: bool = False,
    hub_token: Optional[str] = None,
    hub_endpoint: Optional[str] = None,
    in_place: bool = False,
) -> str:
    """Put the agent on one host and return the key it minted.

    `hub_token`, where given, is the hub's read-only token (D184): copied as an owner-only file
    over the same connection and read into the agent's environment as `HF_TOKEN` when it starts,
    so it never appears in a command line, the agent's settings or the provider's instance spec.
    `hub_endpoint` goes with it as `HF_ENDPOINT`: the token is sent only to the hub it was checked
    against — or alone, a hub that needs no token. Where neither is given, the file an earlier agent
    here was given is removed (D395).

    `in_place`: the machine is a container build's image (D208) — the agent fetches the build's
    weights beside its server and runs nothing; the pool's start-up script starts the server.

    `run(command) -> (code, output)` and `push(data, path) -> (code, output)` are the pool's
    existing ways of reaching a rented host: one SSH exec, and one with a file on its input.
    """
    async def reached(answer) -> tuple[int, str]:
        code, output = await answer
        if code != 0 and _LOGIN_WANTED_A_TERMINAL in output:
            # The start-up script turns this off (`no_terminal_multiplexer_command`) but has not got
            # there yet, and nothing sent over SSH can: the login takes every command. So it is a
            # machine not ready, asked again on a later pass, never one whose agent failed.
            raise HostNotReachable("its login still opens a terminal for every command, so none runs yet")
        return code, output

    code, found = await reached(run("command -v python3 || true"))
    if code != 0:
        # The command cannot fail on the machine (`|| true`), so a failure is the connection's.
        # Found live: a booting machine refusing SSH was read as "no python3", three times, and
        # a vLLM host — which cannot fetch its weights without an agent — was left for dead.
        raise HostNotReachable(f"SSH did not get through yet: {found.strip()[:200]}")
    if not found.strip():
        raise AgentInstallFailed(
            "this host has no python3, so it runs without an agent "
            "(an image that carries one — the provider's own build, say — would get it one)"
        )

    code, output = await reached(push(archive.read_bytes(), ARCHIVE))
    if code != 0:
        raise AgentInstallFailed(f"the agent could not be copied: {output.strip()[:200]}")

    # Where this engine's weights go, for an engine the agent fetches for (D97). Only then:
    # an engine that fetches for itself keeps its models where it always has, and the agent
    # measures free disk there.
    models_flag = f"--models-path {shlex.quote(models_path)} " if models_path else ""
    # The hub's token and address, for the agent's environment alone (D184).
    hub_lines = f"HF_TOKEN={shlex.quote(hub_token)}\nexport HF_TOKEN\n" if hub_token else ""
    if hub_endpoint:
        hub_lines += f"HF_ENDPOINT={shlex.quote(hub_endpoint)}\nexport HF_ENDPOINT\n"
    # An earlier agent's token goes first, and what a copy of it cut short left beside it (D395).
    code, output = await reached(run(
        f"mkdir -p {REMOTE_DIR} && chmod 700 {REMOTE_DIR} && rm -f {SETTINGS} {HUB_ENV} {HUB_ENV}.new && "
        f"python3 {ARCHIVE} -c {SETTINGS} init "
        f"--host 127.0.0.1 --port {agent_port} "
        # Which engine this machine runs (D93): the agent holds models and reads settings in
        # that engine's terms, and one told the wrong name would fetch the wrong weights.
        f"--engine {shlex.quote(engine)} "
        f"{models_flag}"
        f"--engine-url http://127.0.0.1:{engine_port} "
        f"--heartbeat-file {HEARTBEAT} "
        + (
            # A machine that is a container build's image (D208): weights only, never Docker, and
            # nothing to restart — the start-up script waits for the weights and starts the server.
            "--in-place"
            if in_place else
            # An engine the agent installs and runs itself (ONNX Runtime, S15): from the locked set
            # it carries, and restarted by the agent — no start-up material of the pool's (D150).
            "--install-engines"
            if installs_engine else
            # On a host the pool created, what restarts the engine is the pool's own start-up
            # material — fixed at installation, never sent over the protocol (D63 amending D41).
            f"--restart-command {ENGINE_RESTART} --engine-env-file {ENGINE_ENV}"
        )
    ))
    if code != 0:
        raise AgentInstallFailed(f"the agent could not be set up: {output.strip()[:200]}")
    minted = _KEY.search(output)
    if minted is None:
        raise AgentInstallFailed("the agent did not mint a key this pool could read")

    environment = ""
    if hub_lines:
        code, output = await reached(push(hub_lines.encode(), HUB_ENV))
        if code != 0:
            # Its output is the machine's shell's, never the token: the token went on its input.
            raise AgentInstallFailed(f"the hub's read token or address could not be copied: {output.strip()[:200]}")
        environment = f". {HUB_ENV}; "

    # Started detached, so it outlives this SSH session; its log stays on the host for an
    # operator who goes looking, and carries no request content.
    #
    # An agent already running here — from a supervisor that has since restarted and, having
    # kept no secret, minted a new key — is stopped first. Found live: the old one kept the
    # port, the new one never bound, the check found the old one and said "started", and the
    # pool spent the host's whole life being refused by an agent holding the previous key.
    # The pattern names the agent's process and cannot match the shell that runs it
    # (`AGENT_PROCESS`); a BSD `pkill` spares its ancestors, a Linux one does not.
    try:
        code, output = await reached(run(
            f"pkill -f '{AGENT_PROCESS}' 2>/dev/null; sleep 0.5; "
            f"({environment}setsid nohup python3 {ARCHIVE} -c {SETTINGS} serve "
            f">{REMOTE_DIR}/agent.log 2>&1 &) ; sleep 1; "
            f"kill -0 $(pgrep -f '{AGENT_PROCESS}' | head -1) 2>/dev/null && echo started"
        ))
    except HostNotReachable:
        raise  # the login took the command, so nothing was stopped
    except Exception as exc:  # noqa: BLE001 - said like any other failure, and what it may have stopped
        raise AgentInstallFailed(f"the agent could not be started: {exc or type(exc).__name__}", agent_stopped=True) from exc
    if code != 0 or "started" not in output:
        raise AgentInstallFailed(f"the agent did not start: {output.strip()[:200]}", agent_stopped=True)
    return minted.group(1)


def push_command(path: str) -> str:
    """The far side of a file copy: one shell command reading the file from its input. Written beside
    it, readable by its owner alone, and moved into place whole: an agent running there reads its own
    archive as it goes, and a copy cut short would leave it none."""
    into, coming = shlex.quote(path), shlex.quote(f"{path}.new")
    return (f"mkdir -p {shlex.quote(REMOTE_DIR)} && (umask 077; cat > {coming}) && chmod 600 {coming} "
            f"&& mv -f {coming} {into}")
