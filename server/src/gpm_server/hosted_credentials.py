"""A hosted API's key, typed into the console (S13, D171).

A hosted host is sent its requests by the router and probed by the supervisor, so — unlike a
rented provider's credential, which only the supervisor uses (D130) — its key is read by both
processes. It is kept in the credential store's `hosted/` directory, one owner-only file per host,
written only by the supervisor (from the console, write-once) and read by both; the two processes
still never call each other.

A key is used in one order: the host's own `bearer_env` (or `basic_env`), when the file names one,
always; else one typed into the console for that host, **only while the host's address is on the
server it was saved for** — the same scheme, host and port (D232; D171 bound it to the whole
address) — so neither a changed file nor a live edit can steer a typed key to a server the admin key
chose afterwards; else none, and the host waits for one. Another path on the same server — Google's
native API beside its OpenAI-compatible one — is the same provider, and takes it.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

import httpx

from .config import GEMINI_ENGINE, HostConfig, PoolConfig, PoolSettings
from .credentials import CredentialStore, CredentialStoreUnsafe, StoredCredential
from .transports import build_client

log = logging.getLogger(__name__)

#: The store's directory for hosted keys, inside the pool's credential directory.
HOSTED_DIR = "hosted"
#: A host whose key can be typed in has an id that can name a file: never a path.
HOST_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")


class HostedKeys(CredentialStore):
    """The store's `hosted/` directory. Creating it creates the credential directory first, owner-only,
    so the directory it sits in is never one others can reach."""

    def __init__(self, config: PoolConfig):
        self.parent = CredentialStore(config.credentials_dir())
        super().__init__(Path(self.parent.directory) / HOSTED_DIR)

    def _ensure_directory(self) -> None:
        self.parent._ensure_directory()
        super()._ensure_directory()

    def check(self) -> None:
        self.parent.check()
        super().check()


def origin(url: str) -> str:
    """A URL's server: its scheme, host and port, in one spelling — `https://Host:443/x` and
    `https://host/y` are the same server."""
    try:
        parts = urlsplit(url or "")
        port = parts.port
    except ValueError:
        return ""
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    if not scheme or not host:
        return ""
    if host.count(":") > 1:
        host = f"[{host}]"
    default = {"https": 443, "http": 80}.get(scheme)
    return f"{scheme}://{host}" + (f":{port}" if port is not None and port != default else "")


def endpoint(host: HostConfig) -> dict[str, Any]:
    """Where a host's typed key may be sent: the server its address is on (D232)."""
    return {"origin": origin(host.transport.base_url or "")}


def _bound(record: StoredCredential, host: HostConfig) -> bool:
    """Whether a typed key may go where the host points now: the same server it was saved for — a
    key saved before D232, bound to a whole address, is read by that address's server."""
    here = origin(host.transport.base_url or "")
    if not here:
        return False
    saved = record.endpoint
    if "origin" in saved:
        return saved == {"origin": here}
    return set(saved) == {"base_url"} and origin(str(saved.get("base_url") or "")) == here


def names_its_own(host: HostConfig) -> bool:
    """The file names where the key comes from (`bearer_env`, `basic_env`): a typed one is never used."""
    return bool(host.transport.bearer_env or host.transport.basic_env)


def stored(config: PoolConfig, host: HostConfig) -> Optional[StoredCredential]:
    """The key typed in for this host, if there is one and it may be sent where the host now points."""
    if host.kind != "hosted" or names_its_own(host) or not HOST_ID.match(host.id):
        return None
    try:
        record = HostedKeys(config).get(host.id)
    except (OSError, ValueError, KeyError, CredentialStoreUnsafe) as exc:
        log.error("the key typed in for host %s cannot be read: %s", host.id, exc)
        return None
    if record is None or not _bound(record, host):
        return None
    return record


def stamp(config: PoolConfig, host: HostConfig) -> Optional[float]:
    """When the key in use was saved — what tells a process that its client is out of date."""
    record = stored(config, host)
    return record.set_at if record is not None else None


def client(config: PoolConfig, host: HostConfig, base_url: Optional[str] = None,
           settings: Optional[PoolSettings] = None) -> httpx.AsyncClient:
    """The client a configured host is reached with: its transport, and a typed key where it takes one."""
    return keyed_client(config, host, base_url, settings)[0]


def keyed_client(config: PoolConfig, host: HostConfig, base_url: Optional[str] = None,
                 settings: Optional[PoolSettings] = None) -> tuple[httpx.AsyncClient, Optional[float]]:
    """The client, and the stamp of the key it holds — from one reading of the store, so the stamp
    a process keeps is always the key its client sends, never one read a moment before or after."""
    record = stored(config, host)
    built = build_client(host.transport, settings or config.pool, base_url,
                         bearer=record.value if record is not None else None)
    return keyed_as(host.engine, built), (record.set_at if record is not None else None)


def keyed_as(engine: Optional[str], built: httpx.AsyncClient) -> httpx.AsyncClient:
    """A client's key in the header its engine's provider reads: Google's native endpoints take it
    in their own, never as a bearer (D231). Every client a hosted host's key is put in — its host's,
    and the console's test of a key typed in — goes through here."""
    if engine == GEMINI_ENGINE:
        said = built.headers.pop("authorization", None)
        if said and said.lower().startswith("bearer "):
            built.headers["x-goog-api-key"] = said[len("bearer "):]
    return built


def describe(config: PoolConfig, host: HostConfig) -> dict[str, Any]:
    """Where a hosted host's key comes from — never the key."""
    transport = host.transport
    if transport.bearer_env or transport.basic_env:
        variable = transport.bearer_env or transport.basic_env
        return {"source": "environment" if os.environ.get(variable) else "missing", "variable": variable,
                "can_type": False, "set_at": None}
    if not HOST_ID.match(host.id):
        return {"source": "missing", "variable": None, "can_type": False, "set_at": None,
                "detail": "this host's id cannot name a key file: lower-case letters, digits, '-' and '_'"}
    try:
        record = HostedKeys(config).get(host.id)
    except (OSError, ValueError, KeyError, CredentialStoreUnsafe):
        record = None
    if record is None:
        return {"source": "missing", "variable": None, "can_type": True, "set_at": None}
    if not _bound(record, host):
        return {"source": "withheld", "variable": None, "can_type": True, "set_at": record.set_at,
                "detail": "the key was saved for another server; type it again for this one"}
    return {"source": "stored", "variable": None, "can_type": True, "set_at": record.set_at}
