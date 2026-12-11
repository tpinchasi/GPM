"""The server's settings, read once from its environment when it starts (docs/spec/mcp-server.md §2).

A setting that is wrong stops the server with one line naming the setting — never the key itself:
the client that started it shows that line to the person, and a server that ran on with a wrong
key or an address that sends it in the clear would do worse than not running.
"""

from __future__ import annotations

import dataclasses
import ipaddress
import os
import stat
from pathlib import Path
from typing import Mapping, Optional
from urllib.parse import urlsplit

from gpm_client.config import pool_root

#: Keys of the pool's other roles, by the prefix the pool mints them with: refused at start, named
#: by their role (never shown), as the agent refuses other roles' keys by name (D40).
OTHER_ROLES = {
    "gpmx_": "the admin key",
    "gpmp_": "a provisioning key",
    "gpmw_": "a workload's key",
    "gpmg_": "an agent's key",
}

#: The tools whose model may be named in the settings, and the setting that names it.
MODEL_SETTINGS = {
    "ask": "GPM_MCP_MODEL_ASK",
    "draw_picture": "GPM_MCP_MODEL_PICTURE",
    "transcribe": "GPM_MCP_MODEL_TRANSCRIBE",
}

#: The longest a key file may be: a key is a line, never a document.
_KEY_FILE_MOST = 4096
DEFAULT_URL = "http://127.0.0.1:8080"


class SettingsError(Exception):
    """A setting the server will not start with; the message names the setting, never the key."""


@dataclasses.dataclass(frozen=True)
class Settings:
    url: str
    #: The app key. Never in a repr, a log line, a result or a progress message.
    key: str = dataclasses.field(repr=False)
    #: The folders inputs may be read from, each resolved (links followed) once, at start; the
    #: output folder is readable too, besides these.
    folders: tuple[Path, ...] = ()
    #: Why there are none, where none were named and the start folder could not be taken.
    no_folders_because: Optional[str] = None
    output: Path = Path("~/gpm-output").expanduser()
    max_file_bytes: int = 24 * 1024 * 1024
    #: 0: pictures are never returned inline, only by path.
    inline_picture_bytes: int = 1024 * 1024
    max_wait_s: float = 600.0
    keep_on: Optional[str] = None
    models: Mapping[str, str] = dataclasses.field(default_factory=dict)
    #: The person's home folder, which a path given as `~/…` is read from.
    home: Path = Path("~").expanduser()

    @classmethod
    def from_env(cls, env: Mapping[str, str], *, cwd: Optional[str] = None,
                 home: Optional[str] = None) -> "Settings":
        """The settings `env` gives — the process's environment, where the client put them. `cwd`
        and `home` are the folder the server was started in and the person's home folder."""
        home_dir = Path(home if home is not None else os.path.expanduser("~"))
        url = _url(env.get("GPM_URL") or DEFAULT_URL)
        key = _key(env)
        folders, why = _folders(env.get("GPM_MCP_FOLDERS", ""), cwd if cwd is not None else os.getcwd(), home_dir)
        output = _output(env.get("GPM_MCP_OUTPUT") or str(home_dir / "gpm-output"), home_dir)
        keep_on = env.get("GPM_MCP_KEEP_ON") or None
        if keep_on is not None and keep_on not in ("owned", "no_hosted"):
            raise SettingsError(f"GPM_MCP_KEEP_ON is owned or no_hosted, not {keep_on!r}")
        models = {tool: env[name].strip() for tool, name in MODEL_SETTINGS.items() if env.get(name, "").strip()}
        return cls(
            url=url, key=key, folders=folders, no_folders_because=why, output=output,
            max_file_bytes=int(_number(env, "GPM_MCP_MAX_FILE_MB", 24, least=0.001) * 1024 * 1024),
            inline_picture_bytes=int(_number(env, "GPM_MCP_INLINE_PICTURE_KB", 1024, least=0) * 1024),
            max_wait_s=_number(env, "GPM_MCP_MAX_WAIT_S", 600, least=0),
            keep_on=keep_on, models=models, home=home_dir,
        )


def _number(env: Mapping[str, str], name: str, default: float, *, least: float) -> float:
    given = env.get(name, "").strip()
    if not given:
        return float(default)
    try:
        value = float(given)
    except ValueError:
        raise SettingsError(f"{name} is a number, not {given!r}") from None
    if not value >= least or value == float("inf"):
        raise SettingsError(f"{name} is a number of at least {least:g}, not {given!r}")
    return value


def _url(given: str) -> str:
    """The pool's address: http or https, no credentials in it, and plain http only to this
    machine — off it, the key would cross the network in the clear (app contract §3)."""
    try:
        parts = urlsplit(given.strip())
        hostname = parts.hostname
        credentials = parts.username is not None or parts.password is not None
    except ValueError:
        raise SettingsError("GPM_URL is not an address") from None
    # Never said back: an address may carry a password, and this line is written to a log.
    if credentials or "@" in parts.netloc:
        raise SettingsError("GPM_URL carries a user or password: give the pool's address alone, and the key "
                            "in GPM_API_KEY or GPM_API_KEY_FILE")
    if parts.scheme not in ("http", "https") or not hostname:
        raise SettingsError("GPM_URL is not an http:// or https:// address")
    if parts.scheme == "http" and not _loopback(parts.hostname):
        raise SettingsError(f"GPM_URL is plain http to {parts.hostname}, which is not this machine: the key would "
                            "cross the network unencrypted. Use the pool's https:// address")
    return pool_root(given)


def _loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _key(env: Mapping[str, str]) -> str:
    given, path = env.get("GPM_API_KEY", ""), env.get("GPM_API_KEY_FILE", "")
    if given and path:
        raise SettingsError("both GPM_API_KEY and GPM_API_KEY_FILE are set: set one of them")
    if path:
        key = _key_file(path)
    elif given:
        key = given.strip()
    else:
        raise SettingsError("no app key: set GPM_API_KEY, or GPM_API_KEY_FILE to an owner-only file holding it")
    if not key or any(c.isspace() for c in key) or not key.isprintable():
        raise SettingsError("the app key is empty, or holds spaces or characters a key never has")
    for prefix, role in OTHER_ROLES.items():
        if key.startswith(prefix):
            raise SettingsError(f"the key given is {role}, not an app key: this server uses an app key alone "
                                "(gpm app create <name> makes a named one)")
    return key


def _key_file(given: str) -> str:
    path = Path(given).expanduser()
    try:
        info = path.stat()
    except OSError:
        raise SettingsError("GPM_API_KEY_FILE names no file this server can read") from None
    if not stat.S_ISREG(info.st_mode):
        raise SettingsError("GPM_API_KEY_FILE does not name a file")
    if os.name == "posix" and info.st_mode & 0o077:
        raise SettingsError("GPM_API_KEY_FILE may be read by others than its owner: make it owner-only "
                            "(chmod 600)")
    try:
        with path.open("rb") as file:
            data = file.read(_KEY_FILE_MOST + 1)
    except OSError:
        raise SettingsError("GPM_API_KEY_FILE names no file this server can read") from None
    if len(data) > _KEY_FILE_MOST:
        raise SettingsError("GPM_API_KEY_FILE holds more than a key")
    try:
        return data.decode("utf-8").strip()
    except UnicodeDecodeError:
        raise SettingsError("GPM_API_KEY_FILE holds more than a key") from None


def expand(given: str, home: Path) -> Path:
    """A path as given, `~` and `~/…` read as the home folder."""
    if given == "~":
        return home
    if given.startswith("~/") or given.startswith("~" + os.sep):
        return home / given[2:]
    return Path(os.path.expanduser(given))


def _absolute(name: str, given: str, home: Path) -> Path:
    path = expand(given, home)
    if not path.is_absolute():
        raise SettingsError(f"{name} is a whole path (from / or ~), not {given!r}")
    return path


def _output(given: str, home: Path) -> Path:
    """The output folder: whole, and never the root, the home folder or a folder holding it — a
    setting saying where results go must not open the person's files to reads (§4)."""
    path = _absolute("GPM_MCP_OUTPUT", given, home)
    real = Path(os.path.realpath(path))
    home_real = Path(os.path.realpath(home))
    if real.parent == real or real == home_real or home_real.is_relative_to(real):
        raise SettingsError("GPM_MCP_OUTPUT is the file system's root, the home folder or a folder holding it: "
                            "name a folder of its own, as ~/gpm-output")
    return path


def _folders(given: str, cwd: str, home: Path) -> tuple[tuple[Path, ...], Optional[str]]:
    """The folders named (`GPM_MCP_FOLDERS`, separated as PATH is), or else the folder the server
    was started in — never the file system's root or the home folder itself, which a client may
    start a server in and which are never taken unless named."""
    named = [part for part in given.split(os.pathsep) if part.strip()]
    if named:
        folders = []
        for part in named:
            path = _absolute("GPM_MCP_FOLDERS", part.strip(), home)
            real = Path(os.path.realpath(path))
            if not real.is_dir():
                raise SettingsError(f"GPM_MCP_FOLDERS names {part.strip()!r}, which is not a folder")
            folders.append(real)
        return tuple(dict.fromkeys(folders)), None
    start = Path(os.path.realpath(cwd))
    if start.parent == start:
        return (), ("the server was started in the file system's root, which is never read unless named: "
                    "set GPM_MCP_FOLDERS")
    if start == Path(os.path.realpath(home)):
        return (), "the server was started in the home folder, which is never read unless named: set GPM_MCP_FOLDERS"
    return (start,), None
