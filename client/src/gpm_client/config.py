"""Environment-variable configuration, per docs/spec/app-contract.md §4."""

from __future__ import annotations

import os
import ssl
from typing import Any


def env_url(default: str = "http://127.0.0.1:8080") -> str:
    return os.environ.get("GPM_URL", default)


def pool_root(url: str) -> str:
    """The pool's root, which the SDK adds its paths to: the address as given, less a trailing
    `/v1`. A pool hands out its OpenAI-style address, `…/v1`, for any OpenAI-compatible client;
    the SDK adds `/v1` itself, so that address would otherwise become `…/v1/v1/…` (found live)."""
    root = url.strip().rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")].rstrip("/")
    return root


def env_api_key() -> str | None:
    return os.environ.get("GPM_API_KEY")


def env_ca_file() -> str | None:
    """`GPM_CA_FILE`: the CA certificates (PEM) a pool's certificate is checked against."""
    return os.environ.get("GPM_CA_FILE") or None


def tls_context(verify: Any = None) -> ssl.SSLContext | None:
    """How a pool's certificate is checked, as a context for the client's transport — or None for
    the system's authorities, as httpx does by default.

    `verify` is a CA file (a path), an `ssl.SSLContext` the caller built, or True; None reads
    `GPM_CA_FILE`. Checking cannot be turned off: a bearer key sent to a server not checked is a
    key handed to whoever answers."""
    if verify is False:
        raise ValueError("the pool's certificate is always checked: give the CA file that signed it "
                         "(verify='/path/to/ca.pem' or GPM_CA_FILE), not verify=False")
    if verify is None:
        verify = env_ca_file()
        if verify is None:
            return None
    if verify is True:
        return None
    if isinstance(verify, ssl.SSLContext):
        return verify
    if isinstance(verify, (str, os.PathLike)):
        return ssl.create_default_context(cafile=os.path.expanduser(os.fspath(verify)))
    raise TypeError(f"verify is a CA file's path, an ssl.SSLContext or True, not {type(verify).__name__}")
