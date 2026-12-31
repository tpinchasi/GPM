"""Ollama's server, run by this agent on a machine whose owner lets it install engines (D150).

Until S9, Ollama was the machine owner's service: the agent asked it for models and, to apply the
pool's numbers, ran the owner's restart command. On a machine with `install_engines: true` the
agent installs Ollama itself (`installs`) and runs it, as it runs whisper.cpp's server (D148):

- **A fixed command**: `<version directory>/ollama serve`, nothing else — the program from the
  version the agent installed, and one constant argument.
- **On loopback, at the engine URL's port**, with the models directory the agent's settings name
  (`~/.ollama/models` unless set, so nothing already downloaded is downloaded again), and the
  pool's numbers — workers, models held, context — as the environment Ollama reads them from,
  built from integers by the engine's adapter. Of the agent's own environment it is given only
  the names `platform.program_environment` keeps, and the proxy and CA file its pulls go through
  (`sources.fetch_environment`) — never a credential, never an `OLLAMA_*` setting the agent did
  not write.
- **Recognised as its own** by a record of what it started — the port among it — and the
  process's command line, exactly the argument list it was started with (`platform.recognised`;
  on Windows, the time the process was created), so that it is still known as the agent's own
  after the agent restarts, a process number that has since gone to another program is never
  signalled, and another agent's server on another port is never taken for it.
- **Never over something it did not start.** If anything else answers on the port — the Ollama
  app, or an `ollama serve` the owner started — the agent reports it and leaves it alone.

The record, the pool's numbers and the log live in the engine's own directory under the engines
directory, beside its versions — one per port (`app.default_installer`), so two agents on one
machine keep two. The log begins afresh with each start, the one before kept beside it
(`platform.rotate_log`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

import httpx

from . import platform as host_platform
from . import sources

log = logging.getLogger("gpm_agent")

#: What was started, the pool's numbers, and the server's log, in the engine's directory.
RECORD_FILE = "server.json"
ENVIRONMENT_FILE = "environment.json"
LOG_FILE = "ollama.log"

#: The pool's numbers as Ollama reads them — the only names the agent ever writes for it, and the
#: only ones read back from its own file (`engines.OllamaFacts.launch_environment` builds them).
POOL_NAMES = ("OLLAMA_NUM_PARALLEL", "OLLAMA_MAX_LOADED_MODELS", "OLLAMA_CONTEXT_LENGTH")

#: The longest one look at the server may take. Short: the facts look on every pass.
ANSWER_TIMEOUT_S = 3.0

#: Between looks while the server starts.
POLL_S = 0.25

#: How long a process found running is taken to be the server on the strength of one look at its
#: command line — well under one of the pool's passes, so a number that has gone to another
#: process is not mistaken for the server for long.
IDENTITY_TRUSTED_S = 2.0

#: How far back the log is read for the line that says why a server stopped.
_LOG_TAIL_BYTES = 16384

#: What Ollama prints about each request it serves, and what it prints only when asked to debug —
#: which can carry what a client sent. Never a reason, and never reported.
_PER_REQUEST = ("[GIN]", "level=DEBUG", "level=TRACE")

#: What a line of the log says when it is a reason.
_ERROR_WORDS = ("error", "failed", "not found")


def serve_argv(program: Path) -> list[str]:
    """The whole command the server is started with: the installed program, and `serve`."""
    return [str(program), "serve"]


def _last_error_line(log: Optional[str], offset: int) -> Optional[str]:
    """The last line naming an error that the server wrote to its log since it was started — what
    the operator would read, such as `Error: listen tcp 127.0.0.1:11434: bind: address already in
    use`. Never a line about a request, nor one written for debugging, nor an indented one: the
    reason travels to the pool, and those can carry what a client sent."""
    if not log:
        return None
    try:
        with open(log, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(offset, handle.tell() - _LOG_TAIL_BYTES))
            lines = handle.read().decode(errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        if not line.strip() or line[:1].isspace() or any(marker in line for marker in _PER_REQUEST):
            continue
        if any(word in line.lower() for word in _ERROR_WORDS):
            return line.strip()[:300]
    return None


class OllamaServer:
    def __init__(
        self,
        state_dir: Path,
        *,
        engine_url: str,
        models_path: str,
        client: httpx.AsyncClient,
        os_name: Optional[str] = None,
        port: Optional[int] = None,
        environment: Optional[Callable[[], dict[str, str]]] = None,
        argv: Optional[Callable[[Path], list[str]]] = None,
        what: str = "ollama serve",
    ) -> None:
        """One server, on the engine URL's port — or, for one of the servers kept one per card
        (`ollama_cards`, D190), on `port`, with the whole `environment` it is started with and
        the argument list `argv` makes from the program (the router in front of them is kept the
        same way). `what` names it in what is said about it."""
        self.state_dir = state_dir
        #: The settings refuse an engine URL that is not loopback with a port, for such a host.
        self.port = int(port if port is not None else (urlsplit(engine_url).port or 11434))
        self.models_path = models_path
        self.client = client
        self.os_name = os_name
        self.what = what
        self._environment = environment
        self._argv = argv or serve_argv
        #: Asked of the engine URL itself, as always; of its own port where it has one.
        self._version_url = "/api/version" if port is None else f"http://127.0.0.1:{self.port}/api/version"
        self.foreign_reason = (
            f"something this agent did not start already answers on port {self.port}: quit the Ollama "
            "you started yourself, and remove it from login items, to let the agent run it"
        )
        self._process: Optional[host_platform.Process] = None
        self._record: Optional[dict[str, Any]] = None
        self._record_read = False
        #: The last record of a server that stopped reading as this agent's while it may still run (`_disown`).
        self._disowned: Optional[dict[str, Any]] = None
        #: A process recorded before this agent started, found to be its server, and when —
        #: looked at again once that is more than `IDENTITY_TRUSTED_S` ago.
        self._confirmed: Optional[tuple[int, float]] = None

    # --- the pool's numbers ---

    def pool_environment(self) -> Optional[dict[str, str]]:
        """The pool's numbers the server is started with, as last stored — None if never."""
        try:
            stored = json.loads((self.state_dir / ENVIRONMENT_FILE).read_text())
        except (OSError, ValueError):
            return None
        if not isinstance(stored, dict):
            return None
        return {
            name: value for name, value in stored.items()
            if name in POOL_NAMES and isinstance(value, str) and value.isdigit()
        }

    def set_pool_environment(self, environment: dict[str, str]) -> bool:
        """Store the pool's numbers for the next start; True when they changed."""
        if self.pool_environment() == environment:
            return False
        host_platform.private_dir(self.state_dir, parents=True, exist_ok=True)
        target = self.state_dir / ENVIRONMENT_FILE
        draft = target.with_name(target.name + ".new")
        draft.write_text(json.dumps(environment, indent=2, sort_keys=True))
        os.replace(draft, target)
        return True

    def environment(self) -> dict[str, str]:
        """The server's whole environment: what `platform.program_environment` keeps of the
        agent's own; the proxy and the CA file its pulls go through and trust, where the agent's
        environment or settings name them (`sources.fetch_environment`, D333); the
        pool's numbers; and — last, so nothing overrides them — the address, the models directory
        and `OLLAMA_NO_CLOUD`: this Ollama never reaches Ollama's cloud, which bills an account the
        pool cannot see (D168). Every `OLLAMA_*` name in it is one written here. A server given its
        environment (one of several, D190) is started with that instead — the servers per card are
        given this one, with their own card and port."""
        if self._environment is not None:
            return self._environment()
        own = sources.fetch_environment()
        own.update(self.pool_environment() or {})
        own["OLLAMA_HOST"] = f"127.0.0.1:{self.port}"
        own["OLLAMA_MODELS"] = str(Path(self.models_path).expanduser())
        own["OLLAMA_NO_CLOUD"] = "1"
        return host_platform.program_environment(own, os_name=self.os_name)

    # --- what was started ---

    def _current(self) -> Optional[dict[str, Any]]:
        if not self._record_read:
            try:
                record = json.loads((self.state_dir / RECORD_FILE).read_text())
            except (FileNotFoundError, ValueError):
                record = None
            except OSError:
                return None  # not readable now: read again next time, never "nothing was started"
            self._record_read = True
            if isinstance(record, dict) and isinstance(record.get("pid"), int) and isinstance(record.get("program"), str):
                if record.get("disowned"):
                    self._disowned = record
                else:
                    self._record = record
        return self._record

    def _remember(self, record: dict[str, Any]) -> None:
        host_platform.private_dir(self.state_dir, parents=True, exist_ok=True)
        target = self.state_dir / RECORD_FILE
        draft = target.with_name(target.name + ".new")
        draft.write_text(json.dumps(record, indent=2))
        os.replace(draft, target)
        self._record, self._record_read, self._disowned = record, True, None

    def _forget(self) -> None:
        self._record, self._record_read, self._process, self._confirmed = None, True, None, None
        self._disowned = None
        (self.state_dir / RECORD_FILE).unlink(missing_ok=True)

    def _disown(self, record: dict[str, Any]) -> None:
        """Hold a server no longer, and keep its record: this agent did not see it end, so it may
        still run, and is taken back should it be found to (`_take_back`, D391)."""
        self._remember({**record, "disowned": True})
        self._record, self._process, self._confirmed, self._disowned = None, None, None, self._record

    def _take_back(self) -> bool:
        """Hold again the server this agent last started on this port, if a process of this user runs
        exactly what was recorded for it (`platform.taken_back`, D391). True once it is held.

        `ollama serve` names no port, and another server of this agent or another may run the same
        command: only the very process recorded is looked at again. The router's command names its
        port, so any process running it is looked for."""
        record = self._current() or self._disowned
        if record is None or record.get("port") != self.port:
            return False
        back = host_platform.taken_back(record, search=str(self.port) in (record.get("argv") or []), os_name=self.os_name)
        if back is None:
            return False
        try:
            self._remember(back)
        except OSError:
            self._record, self._disowned = back, None  # held all the same; written at its next change
        self._process, self._confirmed = None, (back["pid"], time.monotonic())
        log.info("took back the %s this agent started before: process %s", self.what, back["pid"])
        return True

    def _own_process(self, record: dict[str, Any]) -> Optional[host_platform.Process]:
        if self._process is not None and self._process.pid == record.get("pid"):
            return self._process
        return None

    def _is_ours(self, pid: int, record: dict[str, Any]) -> Optional[bool]:
        """Is process `pid` the server the record describes? Started by an agent on this port,
        running exactly the argument list recorded for it — and, on Windows, created when the
        record says. A program that has since taken the number is not; nor is another agent's
        server on another port, whose command line is the same. None where it cannot be told now."""
        recorded = record.get("argv")
        if not isinstance(recorded, list) or not recorded or not all(isinstance(part, str) for part in recorded):
            return False
        if record.get("port") != self.port:
            return False
        created = record.get("created")
        return host_platform.recognised(
            pid, recorded, created=created if isinstance(created, int) else None, os_name=self.os_name,
        )

    def _alive(self, record: dict[str, Any], *, fresh: bool = False) -> Optional[bool]:
        """Asked of the process itself when this agent started it; otherwise of the system, with
        its identity looked at again whenever the last look is more than a moment old, or `fresh`
        asks for a look now — a positive answer is kept only that long, and a negative one not at
        all. A look that could not be made (a command that failed or ran out of time) is no
        answer: the last one stands, and is not kept any longer for it — and where there is none, as
        just after the agent restarts, the answer is None: not known, never taken for stopped."""
        own = self._own_process(record)
        if own is not None:
            return own.poll() is None
        pid = record["pid"]
        if not host_platform.alive(pid, os_name=self.os_name):
            self._confirmed = None
            return False
        confirmed = self._confirmed if self._confirmed is not None and self._confirmed[0] == pid else None
        if not fresh and confirmed is not None and time.monotonic() - confirmed[1] < IDENTITY_TRUSTED_S:
            return True
        said = self._is_ours(pid, record)
        if said is None:
            return True if confirmed is not None else None
        self._confirmed = (pid, time.monotonic()) if said else None
        return said

    def ours(self, *, fresh: bool = False) -> bool:
        """Is the server this agent started running now — started by this agent process, or by
        the one before it, and still the same program? `fresh` looks again now."""
        record = self._current()
        return record is not None and self._alive(record, fresh=fresh) is True

    def unread(self) -> bool:
        """Is its process there, and could not be looked at now — so neither its own nor another's?"""
        record = self._current()
        return record is not None and self._alive(record) is None

    def pid(self) -> Optional[int]:
        """The process number recorded for the server this agent started, while a process has it —
        the parent of the runners it starts, one per loaded model (D288) — else None. Not checked
        to be the server: a number gone to another program has no runner of this store's files
        among its children, and so finds none."""
        record = self._current()
        return record["pid"] if record is not None and host_platform.alive(record["pid"], os_name=self.os_name) else None

    def running_version(self) -> Optional[str]:
        record = self._current()
        return record.get("version") if record is not None and self._alive(record) else None

    def why_stopped(self) -> Optional[str]:
        """Why the server this agent started has stopped: its exit, and its last line naming an
        error, if it wrote one."""
        record = self._current()
        if record is None or self._alive(record) is not False:
            return None
        own = self._own_process(record)
        code = own.returncode if own is not None else None
        line = _last_error_line(record.get("log"), int(record.get("log_offset") or 0))
        reason = f"{self.what} exited{f' with code {code}' if code is not None else ''}"
        return f"{reason}: {line}" if line else reason

    # --- what answers on the port ---

    async def answers(self) -> Optional[str]:
        """The version the server on the port says it is, or None if nothing answers so."""
        try:
            response = await self.client.get(self._version_url, timeout=ANSWER_TIMEOUT_S)
            if response.status_code != 200:
                return None
            version = response.json().get("version")
        except (httpx.HTTPError, ValueError, AttributeError):
            return None
        return version if isinstance(version, str) else None

    async def listening(self) -> bool:
        """Does anything at all answer on the port — Ollama or not?"""
        try:
            await self.client.get(self._version_url, timeout=ANSWER_TIMEOUT_S)
        except httpx.ConnectError:
            return False
        except httpx.HTTPError:
            return True  # something took the connection, and did not answer as a server should
        return True

    async def foreign(self) -> bool:
        """Something this agent did not start answers on the port — never its own server whose
        process could not be looked at now, nor one it lost hold of, which is taken back (D391)."""
        if self.ours() or self.unread() or not await self.listening():
            return False
        return not self.ours() and not self._take_back()

    # --- starting and stopping ---

    async def start(self, program: Path, version: Optional[str], timeout_s: float) -> Optional[str]:
        """Start `program serve` and wait for it to answer as `version` — as any version, where
        none is named (a machine the pool rents runs its image's). None once it does; otherwise
        why not — and then whatever was started is left for the caller to stop. An error from the
        system, such as a directory this user may not write, is a reason like any other."""
        if self.ours():
            return "this agent's server is already running"
        if self.unread():
            return f"whether process {(self._current() or {}).get('pid')} is the {self.what} it started could not be read now"
        if await self.listening():
            return self.foreign_reason
        if not program.is_file():
            return f"{program} is not there"
        logs = self.state_dir / "logs"
        log_path = logs / LOG_FILE
        argv = self._argv(program)
        try:
            host_platform.private_dir(logs, parents=True, exist_ok=True)
        except OSError as exc:
            return f"could not prepare its log in {logs}: {exc}"
        try:
            process, offset = host_platform.start(
                argv, env=self.environment(), log=log_path, cwd=self.state_dir,
                note=f"starting {self.what} {version or ''}".rstrip(), os_name=self.os_name,
            )
        except OSError as exc:
            return f"could not start {program}: {exc}"
        self._process = process
        record = {
            "pid": process.pid, "version": version, "program": str(program), "argv": argv, "port": self.port,
            "created": host_platform.creation_time(process.pid, os_name=self.os_name),
            "log": str(log_path), "log_offset": offset, "started_at": time.time(),
        }
        try:
            self._remember(record)
        except OSError as exc:
            # A server nothing records is one nothing would stop once this agent restarts.
            host_platform.end_now(process, os_name=self.os_name)
            self._process = None
            return f"could not record the server it started in {self.state_dir}: {exc}"
        deadline = time.monotonic() + timeout_s
        while self._alive(record):
            said = await self.answers()
            # An answer counts only from a server still running after it.
            if said is not None and self._alive(record):
                if version is None or said == version:
                    return None
                return f"it answered as version {said}, not {version}"
            if time.monotonic() >= deadline:
                return f"it did not answer within {timeout_s:.0f}s of starting"
            await asyncio.sleep(POLL_S)
        return self.why_stopped() or "it exited as it started"

    async def stop(self) -> None:
        """Stop the server this agent started, if it runs — with whatever it started — and forget
        it. A process known only from the record is signalled only once a look now says it is
        that server; one that cannot be looked at now is neither signalled nor forgotten, and the
        stop fails, saying so, to be asked again (an OSError, as an error from the system is)."""
        record = self._current()
        if record is None and self._take_back():
            record = self._current()  # one it lost hold of, still running: its own to stop
        if record is None:
            return
        own = self._own_process(record)
        ended = own is not None  # seen to end by this agent, here; else its record is kept (`_disown`)
        if own is not None:
            await host_platform.stop(own.pid, process=own, os_name=self.os_name)
        else:
            pid = record["pid"]
            if host_platform.alive(pid, os_name=self.os_name):
                said = self._is_ours(pid, record)
                if said is None:
                    raise OSError(f"whether process {pid} is the {self.what} it started could not be read now")
                if said:
                    await host_platform.stop(pid, os_name=self.os_name)
                else:
                    host_platform.not_recognised(pid, record.get("argv") or [], self.what)
                ended = said
        if ended:
            self._forget()
        else:
            self._disown(record)
