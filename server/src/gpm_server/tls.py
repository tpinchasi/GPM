"""The listeners' certificates as given when a process starts (D368), and the check
each one passes before anything is bound.

`gpm serve` and `gpm supervise` take a certificate and its key from a flag or the environment
as well as from the file. What is given at startup is laid over the file's `listen` and
`control` sections each time the file is read — at start, on every reload, and when a candidate
is validated or planned — so the same rules hold whichever said it: off loopback without TLS is
refused, a client CA needs TLS. A flag outranks the environment, which outranks the file.

A private key's password is only ever read from a file named for it, never taken as a value:
a value on a command line is in every process listing, and one in the pool's file is in its
history. It is never logged.
"""

from __future__ import annotations

import datetime
import logging
import os
import ssl
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from .config import ConfigError

log = logging.getLogger("gpm")

FLAG, ENVIRONMENT, FILE = "flag", "environment", "file"
SECTIONS = ("listen", "control")
FIELDS = ("tls_certfile", "tls_keyfile", "tls_keyfile_password_file")
#: A certificate that ends within this many days is warned of at startup.
EXPIRY_WARNING_DAYS = 14

#: The startup settings: (flag, its argparse name, its environment variable), per scope. The
#: unscoped ones are both listeners'; `control_…` the control API's (and console's) alone.
_NAMES = {
    scope: {
        name: (f"--{prefix}{name.replace('_', '-')}", f"{prefix.replace('-', '_')}{name}",
               f"GPM_{prefix.replace('-', '_').upper()}{name.upper()}")
        for name in FIELDS
    }
    for scope, prefix in (("both", ""), ("control", "control-"))
}


@dataclass(frozen=True)
class StartupTLS:
    """What was given at startup, resolved: per section, each field it sets and where from."""

    #: section -> field -> (value, source). A value of None clears the file's.
    values: dict[str, dict[str, tuple[Optional[str], str]]] = field(default_factory=dict)
    #: The flags as given, to start the supervisor beside the router with the same.
    flags: tuple[str, ...] = ()

    def apply(self, raw: dict) -> dict:
        """The file's mapping with these laid over it — a copy; the file's own is untouched."""
        if not self.values:
            return raw
        merged = dict(raw)
        for section, fields in self.values.items():
            given = merged.get(section)
            merged[section] = dict(given) if isinstance(given, dict) else {}
            if "tls_keyfile" not in fields and not merged[section].get("tls_keyfile"):
                continue  # a password file alone, for a listener with no key to open
            for name, (value, _) in fields.items():
                merged[section][name] = value
        return merged


def add_arguments(parser: Any) -> None:
    """The startup flags, on `gpm serve` and `gpm supervise`."""
    helps = {
        "tls_certfile": "the certificate (PEM) both listeners serve: the router and the control API with its console",
        "tls_keyfile": "its private key (PEM)",
        "tls_keyfile_password_file": "a file holding the key's password, if it is encrypted (never the password itself)",
    }
    for scope, names in _NAMES.items():
        for name, (flag, dest, env) in names.items():
            text = helps[name] if scope == "both" else f"the control API's own: {helps[name]}"
            parser.add_argument(flag, dest=dest, default=None, metavar="PATH", help=f"{text}; or {env}")


def resolve(args: Any, environ: Mapping[str, str]) -> StartupTLS:
    """The flags and the environment, each layer giving a certificate and its key together.

    Per listener, first by layer (flag, then environment), then within it the control API's own
    before both listeners'. The key's password file: the most specific given at startup — the control API's own before
    both listeners', then flag before environment — never the file's where the pair was given at
    startup (it was written for the file's key). Where the pair is the file's, a password file
    given at startup opens it."""
    def given(scope: str, layer: str) -> dict[str, str]:
        out = {}
        for name, (_, dest, env) in _NAMES[scope].items():
            value = getattr(args, dest, None) if layer == FLAG else environ.get(env)
            if value:
                out[name] = value
        return out

    def said(scope: str, layer: str, name: str) -> str:
        flag, _, env = _NAMES[scope][name]
        return flag if layer == FLAG else env

    order = {"listen": [("both", FLAG), ("both", ENVIRONMENT)],
             "control": [("control", FLAG), ("both", FLAG), ("control", ENVIRONMENT), ("both", ENVIRONMENT)]}
    values: dict[str, dict[str, tuple[Optional[str], str]]] = {}
    for section, candidates in order.items():
        layers = [(scope, layer, given(scope, layer)) for scope, layer in candidates]
        for scope, layer, values_given in layers:
            if ("tls_certfile" in values_given) != ("tls_keyfile" in values_given):
                have, lack = (("tls_certfile", "tls_keyfile") if "tls_certfile" in values_given
                              else ("tls_keyfile", "tls_certfile"))
                raise ConfigError(f"{said(scope, layer, have)} was given without {said(scope, layer, lack)}: "
                                  "a certificate and its key are given together")
        chosen: dict[str, tuple[Optional[str], str]] = {}
        pair_at = next((i for i, (_, _, v) in enumerate(layers) if "tls_certfile" in v), None)
        if pair_at is not None:
            _, layer, values_given = layers[pair_at]
            chosen["tls_certfile"] = (values_given["tls_certfile"], layer)
            chosen["tls_keyfile"] = (values_given["tls_keyfile"], layer)
        by_scope = sorted(layers, key=lambda entry: entry[0] != ("control" if section == "control" else "both"))
        password = next(((v["tls_keyfile_password_file"], layer) for _, layer, v in by_scope
                         if "tls_keyfile_password_file" in v), None)
        if password is not None:
            chosen["tls_keyfile_password_file"] = password
        elif pair_at is not None:
            chosen["tls_keyfile_password_file"] = (None, layers[pair_at][1])
        if chosen:
            values[section] = chosen
    flags: list[str] = []
    for names in _NAMES.values():
        for flag, dest, _ in names.values():
            value = getattr(args, dest, None)
            if value:
                flags.append(f"{flag}={value}")  # one word: a path starting with "-" stays a value
    return StartupTLS(values, tuple(flags))


_startup = StartupTLS()


def set_startup(startup: Optional[StartupTLS]) -> None:
    """This process's startup settings, laid over the file each time it is read."""
    global _startup
    _startup = startup or StartupTLS()


def startup() -> StartupTLS:
    return _startup


def sources(config: Any) -> dict[str, dict[str, str]]:
    """Where each TLS setting in force came from: `flag`, `environment` or `file` — said by
    `GET /pool/config` and the validate answer. A setting not set is not listed."""
    out: dict[str, dict[str, str]] = {}
    for section in SECTIONS:
        given = _startup.values.get(section, {})
        for name in FIELDS:
            if getattr(getattr(config, section), name, None):
                out.setdefault(section, {})[name] = given[name][1] if name in given else FILE
    return out


def path(value: Optional[str]) -> Optional[str]:
    """A certificate's or key's path as the server is handed it: `~` expanded, as the check reads it."""
    return os.path.expanduser(value) if value else value


def read_password(path: Optional[str]) -> Optional[str]:
    """The key's password, from its file: the whole file less a final line end."""
    if not path:
        return None
    try:
        with open(os.path.expanduser(path), encoding="utf-8") as handle:
            text = handle.read()
    except UnicodeDecodeError:
        # Never the decoder's words: they quote a byte of the password.
        raise ConfigError(f"the key's password file {path} is not UTF-8 text") from None
    except OSError as exc:
        raise ConfigError(f"the key's password file {path} cannot be read: {exc.strerror or exc}") from None
    password = text.rstrip("\r\n")
    if not password:
        raise ConfigError(f"the key's password file {path} is empty")
    return password


def _encrypted(what: str, section: str, keyfile: str) -> str:
    flag, _, env = _NAMES["both" if section == "listen" else "control"]["tls_keyfile_password_file"]
    return (f"{what} TLS key {keyfile} is encrypted: name a file holding its password with "
            f"{flag}, {env} or {section}.tls_keyfile_password_file")


def _open_key(what: str, section: str, path: str, named: str, password: Optional[str],
              password_file: Optional[str]) -> None:
    """The key alone, opened with its password: OpenSSL says only "PEM lib" of a wrong password,
    so it is told apart here. What is said names files, never what is in them."""
    from cryptography.hazmat.primitives.serialization import load_pem_private_key

    with open(path, "rb") as handle:
        data = handle.read()
    try:
        load_pem_private_key(data, password.encode() if password is not None else None)
    except TypeError:
        if password is None:  # encrypted, and no password given
            raise ConfigError(_encrypted(what, section, named)) from None
        # A password for a key that is not encrypted: unused.
    except ValueError as exc:
        if password is not None and "password" in str(exc).lower():
            raise ConfigError(f"{what} TLS key {named} does not open with the password in {password_file}: "
                              "a wrong password") from None
        raise ConfigError(f"{what} TLS key {named} is not a private key in PEM") from None
    except Exception:  # an algorithm this build cannot read: left to OpenSSL's own load below
        pass


class _NoPassword(Exception):
    """An encrypted key met with no password: said instead of OpenSSL asking on the terminal."""


def _no_password() -> bytes:
    raise _NoPassword()


def check(section: str, certfile: Optional[str], keyfile: Optional[str], password_file: Optional[str],
          *, warn: bool = True, now: Optional[datetime.datetime] = None) -> list[str]:
    """Before binding: the files can be read, load as a pair, and the key opens with its password.
    Each failure is a ConfigError in words, naming paths only — never key material nor the
    password. Returns the warnings said (a certificate ending soon, or ended), logged if `warn`."""
    if not certfile:
        return []
    what = "the router's" if section == "listen" else "the control API's"
    for kind, path in (("certificate", certfile), ("key", keyfile)):
        if not path:
            continue
        try:
            with open(os.path.expanduser(path), "rb"):
                pass
        except OSError as exc:
            raise ConfigError(f"{what} TLS {kind} file {path} cannot be read: {exc.strerror or exc}") from exc
    password = read_password(password_file)
    cert, key = os.path.expanduser(certfile), os.path.expanduser(keyfile) if keyfile else None
    _open_key(what, section, key or cert, keyfile or certfile, password, password_file)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    try:
        context.load_cert_chain(cert, key, password=password if password is not None else _no_password)
    except _NoPassword:
        raise ConfigError(_encrypted(what, section, keyfile or certfile)) from None
    except ssl.SSLError as exc:
        if "KEY_VALUES_MISMATCH" in (exc.reason or "").upper():
            raise ConfigError(f"{what} TLS key {keyfile} does not belong to the certificate {certfile}") from None
        raise ConfigError(f"{what} TLS certificate {certfile} and key {keyfile} do not load as a pair: "
                          f"{exc.reason or 'not PEM, or not a certificate and its key'}") from None
    warnings = []
    ends = _not_after(cert)
    if ends is not None:
        now = now or datetime.datetime.now(datetime.timezone.utc)
        if ends <= now:
            warnings.append(f"{what} TLS certificate {certfile} expired on {ends:%Y-%m-%d %H:%M} UTC; "
                            "clients will refuse it until it is replaced and the process restarted")
        elif ends - now <= datetime.timedelta(days=EXPIRY_WARNING_DAYS):
            left = ends - now
            within = f"{left.days} day(s)" if left.days else f"{max(1, left.seconds // 3600)} hour(s)"
            warnings.append(f"{what} TLS certificate {certfile} expires on {ends:%Y-%m-%d %H:%M} UTC, "
                            f"in {within}; renew it and restart the process to serve the new one")
    if warn:
        for line in warnings:
            log.warning("%s", line)
    return warnings


def _not_after(path: str) -> Optional[datetime.datetime]:
    """When the first certificate in the file ends, or None where it cannot be read as PEM."""
    from cryptography import x509

    try:
        with open(path, "rb") as handle:
            data = handle.read()
        start = data.index(b"-----BEGIN CERTIFICATE-----")
        return x509.load_pem_x509_certificate(data[start:]).not_valid_after_utc
    except (OSError, ValueError):
        return None


def check_config(config: Any, sections: tuple[str, ...] = SECTIONS, *, warn: bool = True) -> list[str]:
    """`check` for each of these listeners the configuration in force gives a certificate."""
    warnings = []
    for section in sections:
        settings = getattr(config, section)
        warnings += check(section, settings.tls_certfile, settings.tls_keyfile,
                          settings.tls_keyfile_password_file, warn=warn)
    return warnings
