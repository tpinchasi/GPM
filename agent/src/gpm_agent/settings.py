"""The agent's own configuration — owned by whoever owns this machine, never by the pool.

docs/spec/host-agent.md §4–5. One JSON file, owner-readable only — on Windows, kept under the
user's profile (`outside_profile`). It holds the *hash* of the agent key, never the key; and the
things the pool can ask for but never define: whether models
may be deleted here, the command that restarts the engine, and whether the agent may install and
run the engine itself (§2.3) — and where the hub's token is kept, where its owner keeps it in a
file (`hub_token_file`, D307), never the token.

Two shapes (D214 (1)). Today's names one engine, `engine: <name>`, its settings beside the
machine's — every agent set up so far, and every one on a machine the pool rents. The other names
its engines, `engines: {<name>: {<that engine's settings>}}`, beside the machine's own. Each engine's
settings are read as one `Settings` of today's shape (`for_engine`), so every engine's code reads
what it always read; a file of today's shape is that engine's, unchanged, with today's defaults.
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import stat
import sys
from pathlib import Path
from typing import Any, Mapping, Optional
from urllib.parse import urlsplit

from . import ports, sources

DEFAULT_PATH = "~/.config/gpm-agent/agent.json"
KEY_PREFIX = "gpmg"
#: The pool's other two roles. Refused here by name, so a pasted wrong key says what it is.
FOREIGN_PREFIXES = {"gpma": "an app key", "gpmx": "the admin key"}


class SettingsError(Exception):
    """The file is missing, unsafe or does not make sense. The message is for an operator."""


#: Whether this is Windows, where a file's permission bits mean nothing: Python reports every
#: writable file there as readable and writable by all, so a check of them would refuse every
#: file. There a file is trusted by where it lives instead (`outside_profile`).
WINDOWS = os.name == "nt"

#: The places Windows gives one user alone: the profile, and the local application data in it
#: (named apart, as it can be moved).
PROFILE_VARIABLES = ("USERPROFILE", "LOCALAPPDATA")


def outside_profile(path: str, environ: Mapping[str, str], paths: Any = os.path) -> Optional[str]:
    """Why a file at `path` is not to be trusted on Windows, or None: it lies under this user's
    profile.

    A folder under the profile is the user's, the system's and administrators' alone, by the
    rules Windows gives it. One elsewhere usually is not: a folder made at the root of a drive
    inherits a rule that lets every signed-in user change what is in it — and this agent's
    settings, and the programs they name, decide what runs as its owner. Who may change a folder
    is in its access control list, which only Windows' security API reads and the standard
    library does not reach; so the place decides. Links are followed first, so a junction out of
    the profile counts as where it leads. `paths` is the path module the rules are read with."""
    roots = []
    for name in PROFILE_VARIABLES:
        value = environ.get(name) or ""
        if value and paths.isabs(value):
            roots.append(paths.normcase(paths.realpath(value)))
    if not roots:
        return (
            "cannot be checked: on Windows this agent takes its settings, and the programs it runs, "
            "only from under your profile, and USERPROFILE does not say where that is"
        )
    where = paths.normcase(paths.realpath(path))
    for root in roots:
        try:
            if paths.commonpath([root, where]) == root:
                return None
        except ValueError:  # another drive
            continue
    profile = environ.get("USERPROFILE") or environ.get("LOCALAPPDATA")
    return (
        f"is outside your profile ({profile}). On Windows this agent takes its settings, and the "
        "programs it runs, only from under your profile: a folder elsewhere — one made at the root "
        "of a drive, say — usually lets every user of this machine change what is in it, and so "
        f"what this agent runs as you. Move it under {profile}"
    )


def mint_key() -> str:
    # 32 random bytes: beyond any dictionary, so a plain digest is enough to store.
    return f"{KEY_PREFIX}_{secrets.token_hex(32)}"


#: An agent's identity (D214 (1)): 32 lower-case hex digits, minted at `init`. Not a secret — it
#: tells agents apart, as a copied settings file or disk would not otherwise be told.
_AGENT_ID = re.compile(r"[0-9a-f]{32}")


def _place(path: str) -> str:
    """A path as the system finds it, for telling two apart: `~` expanded, links followed as far as
    the path exists, `.` and `..` folded, and its case folded where the system's names usually
    ignore it — on Windows (`normcase`) and on macOS, whose volumes are case-insensitive unless
    made otherwise (where two names differing only in case are then refused, which is safe)."""
    found = os.path.normcase(os.path.realpath(os.path.expanduser(path)))
    return found.casefold() if sys.platform == "darwin" else found


def _within(path: str, directory: str) -> bool:
    """Whether `path` is `directory` or inside it, both as `_place` gives them."""
    return path == directory or path.startswith(directory if directory.endswith(os.sep) else directory + os.sep)


def mint_agent_id() -> str:
    return secrets.token_hex(16)


def fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


#: Engines whose server this agent starts itself (D148), and so binds where it says.
AGENT_STARTED_ENGINES = frozenset({"whisper-cpp", "onnx", "container", "pytorch"})

#: Engines this agent can install and run itself, where the machine's owner allows it (D150,
#: D157) — those the installer's table names (`installs.RELEASES`).
INSTALLABLE_ENGINES = frozenset({"ollama", "whisper-cpp", "vllm", "onnx", "pytorch"})

#: An engine this agent chooses itself, from the machine, each time it starts (D161): vLLM where
#: the machine runs the builds catalogs carry for it, Ollama anywhere else. Only where it installs
#: engines — it then has to install whichever it chose, and nothing else on the machine could.
AUTO = "auto"
AUTO_ENGINES = ("vllm", "ollama")

#: Every engine this agent knows: the closed list an `engines:` section names its engines from, and
#: protocol 2 scopes an engine's verbs by (D214 (4)).
KNOWN_ENGINES = ("ollama", "vllm", "whisper-cpp", "onnx", "container", "pytorch")

#: What belongs to one engine (D214 (1)): under `engines.<name>` in a file that names its engines;
#: at the top level in one of today's shape, which names one. Everything else is the machine's.
ENGINE_FIELDS = (
    "engine_url", "models_path", "restart_command", "restart_timeout_s", "engine_env_file", "engine_binary",
    "install_engines",
)

#: Where an engine named under `engines:` keeps its models when its entry does not say:
#: `<models_root>/<engine>` (D214 (1)). Never a default for a file of today's shape.
DEFAULT_MODELS_ROOT = "~/gpm-agent-models"

#: Ollama's own store: where an Ollama the machine's owner runs keeps its models, whatever this
#: agent's settings say — so an Ollama named under `engines:` that the agent does not start keeps it.
OLLAMA_STORE = "~/.ollama/models"

#: The free disk an agent keeps on each volume it writes to — where it installs engines and where
#: its models are — when its owner says no other (`min_free_disk_gb`). An agent the pool puts on a
#: machine it rents is given no other, so the pool sizes that machine's disk by this figure, read
#: from this package (D313).
DEFAULT_MIN_FREE_DISK_GB = 10.0

#: The addresses such a server is started on: 127.0.0.1, as the agent passes it, or a name for it.
_SERVER_HOSTS = ("127.0.0.1", "localhost")


def loopback_engine_url_problem(url: str) -> Optional[str]:
    """What is wrong with `url` as the address of a server this agent starts, or None.

    Plain http, on 127.0.0.1, with its port written out — the port is the one the server is
    started on, so it cannot be left to a scheme's default."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return "is not a URL"
    if parts.scheme != "http":
        return "must be plain http: the server it names speaks nothing else"
    if parts.hostname not in _SERVER_HOSTS:
        return "is not this machine's loopback address"
    if port is None:
        return "names no port"
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        return "must be the server's address and nothing more"
    return None


@dataclasses.dataclass
class Settings:
    key_hash: str
    host: str = "127.0.0.1"
    port: int = 8095
    #: The engine this machine runs — or `auto`, for the agent to choose vLLM or Ollama from the
    #: machine each time it starts (D161), where it installs engines.
    engine: str = "ollama"
    engine_url: str = "http://127.0.0.1:11434"
    #: Where the engine keeps its models; free disk is measured here.
    models_path: str = "~/.ollama/models"
    tls_certfile: Optional[str] = None
    tls_keyfile: Optional[str] = None
    #: Plain HTTP off loopback sends the agent key in clear text. Off unless typed here.
    allow_insecure: bool = False
    #: Pulls stop before free disk falls below this. The owner's number; the pool cannot lower it.
    min_free_disk_gb: float = DEFAULT_MIN_FREE_DISK_GB
    #: The machine owner's last word on deletion. The pool cannot change it.
    allow_delete: bool = True
    #: How the engine is restarted here, as an argument list. The pool may ask for it to be
    #: run; it can never say what it is. Absent means the agent cannot restart the engine.
    restart_command: Optional[list[str]] = None
    restart_timeout_s: int = 120
    #: Where the engine's start-up environment is written, for the owner's service definition to
    #: read (a systemd `EnvironmentFile=`, a launch script). The pool supplies numbers; the
    #: owner supplies the path. Absent means the pool cannot change engine settings here.
    engine_env_file: Optional[str] = None
    #: The dead-man timer's heartbeat file, on a host the pool created (D63). The pool writes
    #: this when it installs the agent; on a machine somebody else owns there is no timer, and
    #: the heartbeat verb is refused. Touching it can only ever *postpone* a shutdown the pool
    #: could equally cause by going silent, which is why it needs no other bound.
    heartbeat_file: Optional[str] = None
    #: The engine's program, for an engine this agent starts itself — whisper.cpp's
    #: `whisper-server` (D148). The owner's choice, an absolute path; unset means the one on this
    #: agent's PATH. Not with `install_engines`, where the program is the one the agent installed.
    #: The pool never names a program.
    engine_binary: Optional[str] = None
    #: Whether this agent may install the engine, run it, and switch its version when the pool
    #: asks (D150, D151). The machine owner's word, written by `gpm-agent init --install-engines`;
    #: the pool can never change it. Off unless said.
    install_engines: bool = False
    #: Where installed engines live, an absolute path. Unset: the system's per-user place for an
    #: application's data (`platform.engines_dir`).
    engines_path: Optional[str] = None
    #: Whether this machine runs container builds (S15, D180): `follow` — as the pool's
    #: `containers.enabled` says — or `never`, the machine owner's last word. A container runs its
    #: image's own code on this machine.
    run_containers: str = "follow"
    #: The Docker Engine's socket, an absolute path. Unset: the system's usual place.
    docker_socket: Optional[str] = None
    #: A rented machine that **is** a container build's image (D183, D208): the agent runs beside
    #: the build's own server and never runs Docker; it only fetches the build's weights, which the
    #: pool's start-up script waits for before it starts the server. Set by the pool's install.
    container_in_place: bool = False
    #: Memory kept for the machine's own use, in GB, that no model loaded by this agent may take
    #: (D215 (1)). Unset: a fifth of the machine's memory and at least 4 GB where the accelerator
    #: shares the system's memory. The owner's number; the pool cannot change it. The machine's:
    #: one reserve however many engines this agent runs (D215).
    reserve_memory_gb: Optional[float] = None
    #: The engines this machine runs, by name, each with its own settings (`ENGINE_FIELDS`, D214
    #: (1)) — or None, in a file of today's shape, whose one engine is `engine` with the settings
    #: above. With it, `engine` and the engine's settings are not written at the top level.
    engines: Optional[dict[str, dict[str, Any]]] = None
    #: Where an engine named under `engines:` keeps its models when its entry does not say:
    #: `<models_root>/<engine>`. Unset: `DEFAULT_MODELS_ROOT`. Only with `engines:`.
    models_root: Optional[str] = None
    #: This agent's identity, minted at `init` (D214 (1)) and reported in its facts. Unset in an
    #: agent set up before it existed, until `gpm-agent init --rotate` mints one.
    agent_id: Optional[str] = None
    #: A file holding the hub's token on its first line, an absolute path (`~` expanded), read at
    #: each fetch where this agent's environment has no `HF_TOKEN` (D307) — an agent started with
    #: the machine is given only `PATH` (D154). The owner's choice; the pool never names it, and
    #: the token is never put in any environment, log or answer. The machine's, for every engine.
    hub_token_file: Optional[str] = None
    #: Where this machine fetches from, where it is not the public sources: the administrator's word,
    #: asked at setup where those cannot be reached (`sources`, D333). A mirror of the
    #: model hub; a package index or a directory of wheels; a mirror of GitHub's releases API; the CA
    #: file its fetches trust; the proxy they go through. Each is put into the agent's environment as
    #: it starts, under the name it stands for (`sources.ENVIRONMENT`), where that holds none — an
    #: agent started with the machine is given only `PATH` (D154). The machine's, for every engine;
    #: never the pool's.
    hub_endpoint: Optional[str] = None
    package_index: Optional[str] = None
    releases_api: Optional[str] = None
    ca_file: Optional[str] = None
    https_proxy: Optional[str] = None

    # --- the engines it runs (D214 (1)) ---

    def engine_names(self) -> tuple[str, ...]:
        """The engines this agent runs: today's shape's one, or every one `engines:` names."""
        return (self.engine,) if self.engines is None else tuple(sorted(self.engines))

    def for_engine(self, name: str) -> "Settings":
        """`name`'s settings, as one `Settings` of today's shape: the machine's own beside that
        engine's. For a file of today's shape, these very settings — its one engine's, unchanged.
        For an engine named under `engines:`, what its entry says, else: its band's first port
        (`ports`), and `<models_root>/<engine>` — for Ollama only where this agent starts it, which
        it then does with that store; an Ollama its owner runs keeps Ollama's own."""
        if self.engines is None:
            if name != self.engine:
                raise KeyError(name)
            return self
        said = self.engines[name]
        own = {field: said[field] for field in ENGINE_FIELDS if field in said}
        own.setdefault("engine_url", ports.default_url(name))
        if "models_path" not in own:
            if name == "ollama" and not said.get("install_engines"):
                own["models_path"] = OLLAMA_STORE
            else:
                own["models_path"] = str(Path(self.models_root or DEFAULT_MODELS_ROOT) / name)
        return dataclasses.replace(self, engine=name, engines=None, **own)

    def check(self) -> None:
        if self.engines is not None:
            self._check_engines()
            return
        self._check_one()

    def _check_engines(self) -> None:
        """Settings that name their engines (D214 (1)): the machine's checked as always, each
        engine's as one of today's shape, and their ports against each other (`ports`)."""
        defaults = Settings(key_hash="")
        if self.engine == AUTO:
            raise SettingsError(
                "engine: auto and engines: are exclusive: auto lets this agent choose one engine, vLLM or "
                "Ollama, each time it starts (D161); settings that name their engines name each one"
            )
        astray = [name for name in ("engine", *ENGINE_FIELDS) if getattr(self, name) != getattr(defaults, name)]
        if astray:
            raise SettingsError(
                f"{', '.join(astray)} belong to one engine; with engines:, write them under engines.<engine>"
            )
        if self.container_in_place:
            raise SettingsError(
                "container_in_place is for a machine the pool rents that is a container build's image, "
                "which runs that one engine (engine: container); it is not used with engines:"
            )
        if not isinstance(self.engines, dict) or not self.engines:
            raise SettingsError("engines must name at least one engine, each with its settings: {\"ollama\": {}}")
        for name, said in self.engines.items():
            if name == AUTO:
                raise SettingsError(
                    "auto is not an engine to name under engines: it lets an agent of one engine choose "
                    "vLLM or Ollama as it starts (engine: auto, D161)"
                )
            if name not in KNOWN_ENGINES:
                raise SettingsError(
                    f"engines names {name!r}, which this agent does not know; it runs {', '.join(KNOWN_ENGINES)}"
                )
            if not isinstance(said, dict):
                raise SettingsError(f"engines.{name} must be an object of that engine's settings ({{}} for its defaults)")
            unknown = sorted(set(said) - set(ENGINE_FIELDS))
            if unknown:
                raise SettingsError(
                    f"engines.{name} has settings that are not an engine's: {unknown}. An engine's are "
                    f"{', '.join(ENGINE_FIELDS)}; the rest are the machine's, at the top level"
                )
            for field in ("engine_url", "models_path", "engine_env_file"):
                # An engine_env_file may say null, its default; the others are left out for theirs.
                if field in said and not (isinstance(said[field], str) and said[field]) and not (
                        field == "engine_env_file" and said[field] is None):
                    raise SettingsError(f"engines.{name}.{field} must be text; leave it out for the default")
            timeout = said.get("restart_timeout_s", 1)
            if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 1:
                raise SettingsError(f"engines.{name}.restart_timeout_s must be a whole number of seconds")
        if self.models_root is not None and not (isinstance(self.models_root, str) and self.models_root):
            raise SettingsError(f"models_root must be a directory's path; leave it unset for {DEFAULT_MODELS_ROOT}")
        # The machine's own settings first, so a problem with one is said as the machine's and not
        # an engine's: checked as an agent of today's shape with every engine setting at its default.
        dataclasses.replace(self, engines=None)._check_one()
        views = {name: self.for_engine(name) for name in self.engine_names()}
        for name, view in views.items():
            try:
                view._check_one()
            except SettingsError as problem:
                raise SettingsError(f"engines.{name}: {problem}") from None
        problems = ports.collisions({name: view.engine_url for name, view in views.items()}, self.port)
        if problems:
            raise SettingsError(
                "the engines' ports collide: " + "; ".join(problems)
                + f". Each engine has a band of ports ({ports.BAND_WIDTH} from its first): "
                + ", ".join(f"{name} {start}" for name, start in ports.BANDS.items())
            )
        # Each engine's own directory and environment file: two engines in one would take each
        # other's models and records (`<models>.gpm-state`) for their own, or each other's settings.
        names = sorted(views)
        for at, first in enumerate(names):
            for second in names[at + 1:]:
                one, other = _place(views[first].models_path), _place(views[second].models_path)
                if _within(one, other) or _within(other, one):
                    raise SettingsError(
                        f"engines {first} and {second} keep their models in one directory "
                        f"({views[first].models_path}, {views[second].models_path}): each engine's "
                        "models_path is its own, neither inside the other's"
                    )
                env_files = (views[first].engine_env_file, views[second].engine_env_file)
                if env_files[0] and env_files[1] and _place(env_files[0]) == _place(env_files[1]):
                    raise SettingsError(
                        f"engines {first} and {second} name one engine_env_file ({env_files[0]}): each "
                        "engine's start-up settings are written to a file of its own"
                    )

    def _check_one(self) -> None:
        """Settings of today's shape — or one engine's, as `for_engine` reads them."""
        if self.agent_id is not None and not (isinstance(self.agent_id, str) and _AGENT_ID.fullmatch(self.agent_id)):
            raise SettingsError("agent_id must be the 32 hex digits `gpm-agent init` minted; remove it to mint another")
        if not is_loopback(self.host) and not (self.tls_certfile and self.tls_keyfile):
            if not self.allow_insecure:
                raise SettingsError(
                    f"listening on {self.host} without TLS would send the agent key in clear "
                    "text. Set tls_certfile and tls_keyfile, keep the agent on loopback behind "
                    "an SSH tunnel, or set allow_insecure: true if the network is yours."
                )
        if self.restart_command is not None and (
            not isinstance(self.restart_command, list)
            or not all(isinstance(part, str) for part in self.restart_command)
        ):
            raise SettingsError("restart_command must be a list of strings: an argument list, never a shell line")
        if self.engine_binary is not None and (
            not isinstance(self.engine_binary, str)
            or not Path(self.engine_binary).expanduser().is_absolute()
        ):
            raise SettingsError(
                "engine_binary must be the program's absolute path; leave it unset to use the one "
                "on this agent's PATH"
            )
        if not isinstance(self.install_engines, bool):
            raise SettingsError("install_engines must be true or false")
        if self.run_containers not in ("follow", "never"):
            raise SettingsError("run_containers must be follow (as the pool says) or never")
        if self.docker_socket is not None and (
            not isinstance(self.docker_socket, str) or not Path(self.docker_socket).expanduser().is_absolute()
        ):
            raise SettingsError("docker_socket must be the socket's absolute path; leave it unset for the usual place")
        if self.reserve_memory_gb is not None and (
            isinstance(self.reserve_memory_gb, bool) or not isinstance(self.reserve_memory_gb, (int, float))
            or not 0 <= self.reserve_memory_gb <= 1_000_000
        ):
            raise SettingsError("reserve_memory_gb must be a number of GB, 0 or more; leave it unset for the default")
        if not isinstance(self.container_in_place, bool):
            raise SettingsError("container_in_place must be true or false")
        if self.container_in_place and (self.engine != "container" or self.install_engines):
            raise SettingsError(
                "container_in_place is for a machine that is a container build's image (engine: container), "
                "and installs no engine"
            )
        if self.engines_path is not None and (
            not isinstance(self.engines_path, str) or not Path(self.engines_path).expanduser().is_absolute()
        ):
            raise SettingsError("engines_path must be an absolute path; leave it unset for the system's own place")
        if self.hub_token_file is not None and (
            # `os.path`'s expansion, which leaves a `~user` it cannot find as it is — refused below
            # as relative — where `Path.expanduser` would raise.
            not isinstance(self.hub_token_file, str) or "\x00" in self.hub_token_file
            or not os.path.isabs(os.path.expanduser(self.hub_token_file))
        ):
            raise SettingsError(
                "hub_token_file must be the absolute path of a file holding the hub's token on its first line "
                "(~ is expanded); leave it unset to take the token only from HF_TOKEN in this agent's environment"
            )
        for name in sources.FIELDS:
            value = getattr(self, name)
            wrong = sources.problem(name, value) if value is not None else None
            if wrong:
                raise SettingsError(f"{name} {wrong}; leave it unset for the public source (`gpm-agent sources`)")
        if WINDOWS:
            # What this agent runs: a program the owner named, and the engines it installs.
            for name, value in (("engine_binary", self.engine_binary), ("engines_path", self.engines_path)):
                problem = outside_profile(os.path.expanduser(value), os.environ) if value else None
                if problem:
                    raise SettingsError(f"{name} {value!r} {problem}")
        if self.engine == AUTO and not self.install_engines:
            raise SettingsError(
                "engine: auto lets this agent choose between vLLM and Ollama from the machine, and "
                "install the one it chose; it needs install_engines: true (`gpm-agent init "
                "--install-engines`). Without it, name the engine this machine runs (D161)"
            )
        if self.install_engines:
            if self.engine not in INSTALLABLE_ENGINES and self.engine != AUTO:
                raise SettingsError(
                    f"install_engines: this agent cannot install {self.engine}; it installs "
                    f"{', '.join(sorted(INSTALLABLE_ENGINES))}, or chooses between "
                    f"{' and '.join(AUTO_ENGINES)} itself with engine: {AUTO}"
                )
            if self.restart_command is not None or self.engine_env_file is not None:
                raise SettingsError(
                    "install_engines: the agent runs the engine itself, and restarts it with the "
                    "pool's numbers; remove restart_command and engine_env_file, which are for an "
                    "engine the machine's owner runs (D150)"
                )
            if self.engine_binary is not None:
                raise SettingsError(
                    "install_engines: the agent runs the version of the engine it installed, and "
                    "never another program; remove engine_binary, which names the owner's own (D150)"
                )
            problem = loopback_engine_url_problem(self.engine_url)
            if problem:
                started = "the engine it chooses" if self.engine == AUTO else self.engine
                raise SettingsError(
                    f"engine_url {self.engine_url!r} {problem}. With install_engines this agent "
                    f"starts {started} itself, on 127.0.0.1, and that server has no "
                    "authentication of its own, so it is never put on a network (D150). "
                    "Use http://127.0.0.1:<port>."
                )
        if self.engine in AGENT_STARTED_ENGINES:
            problem = loopback_engine_url_problem(self.engine_url)
            if problem:
                raise SettingsError(
                    f"engine_url {self.engine_url!r} {problem}. This agent starts {self.engine}'s "
                    "server itself, on 127.0.0.1, and that server has no authentication of its "
                    "own, so it is never put on a network: the pool reaches it on this machine or "
                    "through a tunnel (D148). Use http://127.0.0.1:<port>."
                )

    def accepts(self, key: str) -> bool:
        return hmac.compare_digest(fingerprint(key), self.key_hash)


def load(path: str | Path = DEFAULT_PATH) -> Settings:
    path = Path(path).expanduser()
    if not path.exists():
        raise SettingsError(f"{path} does not exist. Run `gpm-agent init` on this machine first.")
    _check_place(path)
    mode = path.stat().st_mode
    if not WINDOWS and mode & (stat.S_IRGRP | stat.S_IROTH | stat.S_IWGRP | stat.S_IWOTH):
        raise SettingsError(f"{path} is readable or writable by others; `chmod 600` it.")
    try:
        body = json.loads(path.read_text())
    except ValueError as exc:
        raise SettingsError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(body, dict):
        raise SettingsError(f"{path} must hold one JSON object of settings")
    known = {field.name for field in dataclasses.fields(Settings)}
    unknown = set(body) - known
    if unknown:
        raise SettingsError(f"{path} has settings this agent does not know: {sorted(unknown)}")
    if "key_hash" not in body:
        raise SettingsError(f"{path} has no key_hash. Run `gpm-agent init`.")
    if body.get("engines") is not None:
        # Said by what the file holds, not by its values: an engine's setting written at the top
        # level beside `engines:` is ambiguous even where it repeats a default.
        if "engine" in body:
            if body["engine"] == AUTO:
                raise SettingsError(
                    f"{path}: engine: auto and engines: are exclusive — auto lets this agent choose one engine, "
                    "vLLM or Ollama, each time it starts (D161); settings that name their engines name each one"
                )
            raise SettingsError(
                f"{path} names both engine and engines: name every engine under engines:, or one with engine:"
            )
        astray = [name for name in ENGINE_FIELDS if name in body]
        if astray:
            raise SettingsError(
                f"{path}: {', '.join(astray)} belong to one engine; with engines:, write them under engines.<engine>"
            )
    elif "models_root" in body:
        raise SettingsError(
            f"{path}: models_root says where engines named under engines: keep their models; this file names "
            "one engine with engine:, whose models_path says where its models are"
        )
    settings = Settings(**body)
    settings.check()
    return settings


def _check_place(path: Path) -> None:
    """On Windows, refuse settings kept where other users may change them (`outside_profile`)."""
    if WINDOWS:
        problem = outside_profile(str(path), os.environ)
        if problem:
            raise SettingsError(f"{path} {problem}.")


def save(settings: Settings, path: str | Path = DEFAULT_PATH) -> Path:
    path = Path(path).expanduser()
    _check_place(path)  # before anything is written, so `init` leaves nothing there
    path.parent.mkdir(parents=True, exist_ok=True)
    # Created owner-only from the first byte, not tightened afterwards; binary on Windows, where
    # a descriptor is otherwise in text mode and doubles the stream's own line endings.
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(descriptor, "w") as handle:
        json.dump(as_file(settings), handle, indent=2)
        handle.write("\n")
    os.chmod(path, 0o600)
    return path


def as_file(settings: Settings) -> dict[str, Any]:
    """What `save` writes: every setting, as today's shape always wrote — less what is unset of
    the newer ones (`engines`, `models_root`, an `agent_id` not minted, `hub_token_file`, the
    sources), so a file of today's shape keeps its shape; and, in a file that names its engines,
    less the one engine's settings at the top level, which belong under `engines:`."""
    said = dataclasses.asdict(settings)
    for name in ("engines", "models_root", "agent_id", "hub_token_file", *sources.FIELDS):
        if said[name] is None:
            del said[name]
    if settings.engines is not None:
        for name in ("engine", *ENGINE_FIELDS):
            del said[name]
    return said
