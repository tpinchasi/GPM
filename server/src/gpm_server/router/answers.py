"""Answers kept for a session, and given again to the same request of it (D245).

Some requests are meant to give the same answer every time they are asked: a recording
transcribed, a text embedded, a picture drawn from a seed. Within one session an app often asks
the same one again — and the pool ran it again, on a GPU or a paid API. Here an answer is kept and
handed back.

**Kept apart by construction, not by a check.** Everything an entry is named by and locked with is
derived from the key the app presents and the session it names:

- the entry's name is a keyed digest of the request, under a key derived from the app's key and
  the session's name — another app, another key or another session derives another name, and
  never finds it;
- the entry itself is encrypted (AES-256-GCM) under a second key derived the same way, with its
  name bound in — so what is on the disk is noise to anyone who does not hold that app key, the
  pool's operator included: the pool keeps app keys only as hashes and cannot derive either.

So a key that is rotated simply stops finding what the old one kept: requests still sent with the
old key, while both are valid, keep finding their entries; requests with the new one keep new
ones; and the old ones are gone when their time is.

An entry lives `ttl_s` from when it was kept and no longer: given again, it is not kept longer.
The entries are in a folder of their own that is the owner's alone, and nothing but an entry —
two hex characters of folder, sixty-four of file — is ever read, written or removed there. A file
that does not decrypt — damaged, or put there by someone else — is no answer, and is removed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
import os
import re
import stat
import time
from pathlib import Path
from typing import Any, Callable, Optional

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from ..engines import multipart
from ..engines.base import CUTOUT, EMBED, ENHANCE, IMAGE, RERANK, SPEECH, TRANSCRIBE

#: The kinds whose answer is the same for the same request, kept without being asked. Not a
#: predict: what a build makes of its own inputs may be drawn afresh each time, and only the app
#: knows — it says `X-GPM-Cache: use`.
SAME_EVERY_TIME = frozenset({TRANSCRIBE, EMBED, RERANK, SPEECH})
#: Kinds never kept, whatever the app says (`X-GPM-Cache: use` included): a recording made better
#: is anyone's recording, and nothing of it is kept (D358); a picture cut out is anyone's
#: picture, as often of a person, and nothing of it is kept either (D3XX).
NEVER_KEPT = frozenset({ENHANCE, CUTOUT})
#: Request headers that change what is answered, or by what: part of what makes a request the same.
DECIDING_HEADERS = ("x-gpm-runtime-class", "x-gpm-unsupported", "x-gpm-keep-on", "x-gpm-priority",
                    "anthropic-version", "anthropic-beta")
#: Headers of an answer kept beside it and given again with it — what a sound is, among them (D346).
KEPT_HEADERS = ("content-type", "content-encoding", "content-disposition", "x-gpm-translated", "x-gpm-dropped",
                "x-gpm-seconds", "x-gpm-sample-rate", "x-gpm-channels", "x-gpm-seed")
#: The folder, inside the directory the operator names, that is the cache's own.
OWN_FOLDER = "v1"
_FOLDER, _ENTRY = re.compile(r"^[0-9a-f]{2}$"), re.compile(r"^[0-9a-f]{64}$")
_TEMPORARY = re.compile(r"^\.[0-9a-f]{64}\.\d+\.[0-9a-f]{8}$")
#: What an app says in `X-GPM-Cache`: keep nothing of this request and give it nothing kept; or
#: keep it though its kind is not one kept by itself (a chat answer the app knows to be the same).
OFF, USE = "off", "use"
_CONTEXT = b"gpm answer cache v1"
#: How often, at most, the directory is swept of what is past its time or over its size.
SWEEP_EVERY_S = 60.0


@dataclasses.dataclass(frozen=True)
class Slot:
    """Where one request's answer is kept, and the key that opens it."""

    name: str
    key: bytes


@dataclasses.dataclass(frozen=True)
class Kept:
    body: bytes
    #: The answer's own headers that are given again with it (`KEPT_HEADERS`), by lower-case name.
    headers: dict[str, str]
    served_model: str
    host_id: str
    runtime_class: str


def might(kind: Optional[str], asked: Optional[str]) -> bool:
    """Whether a request's answer may be one to keep, from its kind and what the app says alone —
    asked first, so that a request that is not is read no further for this."""
    said = (asked or "").strip().lower()
    if kind in NEVER_KEPT:
        return False
    return said != OFF and (said == USE or kind in SAME_EVERY_TIME or kind == IMAGE)


def wanted(kind: Optional[str], asked: Optional[str], streaming: bool, seeded: bool) -> bool:
    """Whether a request's answer is one to keep and to give again."""
    said = (asked or "").strip().lower()
    if streaming or said == OFF or kind in NEVER_KEPT:
        return False
    return said == USE or kind in SAME_EVERY_TIME or (kind == IMAGE and seeded)


def fingerprint(path: str, content_type: str, body: bytes, model: str, build: str,
                headers: Any = None) -> Optional[bytes]:
    """A digest of everything that decides a request's answer: its path, the model and the builds
    it may be served by, the headers that choose what answers or how (`DECIDING_HEADERS`), and
    what it carries — a JSON body by its meaning (key order aside), a form by its parts (their
    names, file names, types and bytes; its boundary aside). None where the body is neither:
    nothing is kept of what cannot be read."""
    digest = hashlib.sha256()
    said = [(headers.get(name) or "").strip() if headers is not None else "" for name in DECIDING_HEADERS]
    for part in (path, model, build, *said):
        digest.update(len(part.encode("utf-8", "surrogateescape")).to_bytes(4, "big"))
        digest.update(part.encode("utf-8", "surrogateescape"))
    kind = content_type.split(";")[0].strip().lower()
    if kind == "multipart/form-data":
        try:
            parts = multipart.parse(content_type, body)
        except (multipart.BadUpload, ValueError):
            return None
        for part in sorted(parts, key=lambda p: (p.name, p.filename or "", hashlib.sha256(p.data).digest())):
            for said in (part.name, part.filename or "", part.content_type or ""):
                digest.update(said.encode("utf-8", "surrogateescape") + b"\0")
            digest.update(hashlib.sha256(part.data).digest())
        return digest.digest()
    try:
        parsed = json.loads(body)
    except (ValueError, RecursionError):
        return None
    if not isinstance(parsed, dict):
        return None
    # ASCII alone: any text, a lone surrogate among it, is written without failing (found in the
    # SDK's review: such a body raised here, and a request that would have been answered was not).
    digest.update(json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii"))
    return digest.digest()


def seeded(content_type: str, body: bytes) -> bool:
    """Whether a JSON request names a whole-number `seed`: a picture drawn from one is the same picture."""
    if content_type.split(";")[0].strip().lower() == "multipart/form-data":
        return False
    try:
        seed = json.loads(body).get("seed")
    except (ValueError, AttributeError):
        return False
    return isinstance(seed, int) and not isinstance(seed, bool)


def slot(token: str, session: str, digest: bytes) -> Slot:
    """The entry of this request for this app key and session: its name, and its key."""
    derived = HKDF(algorithm=hashes.SHA256(), length=64, salt=_CONTEXT,
                   info=session.encode("utf-8", "surrogateescape")).derive(token.encode("utf-8", "surrogateescape"))
    return Slot(name=hmac.new(derived[:32], digest, hashlib.sha256).hexdigest(), key=derived[32:])


class AnswerCache:
    def __init__(self, directory: Path, clock: Callable[[], float] = time.time):
        #: The directory the operator names (or the pool's default), and the folder in it that is
        #: the cache's own: the only one it makes private, and the only one it removes from.
        self.directory, self._clock = Path(directory), clock
        self.own = self.directory / OWN_FOLDER
        self._swept = 0.0

    def _path(self, name: str) -> Path:
        return self.own / name[:2] / name

    def get(self, at: Slot, ttl_s: float) -> Optional[Kept]:
        """The answer kept in this slot, where there is one within its time and it opens with the
        slot's key. Found, it lives its idle time again."""
        path = self._path(at.name)
        try:
            if self._clock() - path.stat().st_mtime > ttl_s:
                path.unlink(missing_ok=True)
                return None
            sealed = path.read_bytes()
            opened = AESGCM(at.key).decrypt(sealed[:12], sealed[12:], at.name.encode())
            length = int.from_bytes(opened[:4], "big")
            said = json.loads(opened[4:4 + length])
            kept = Kept(body=opened[4 + length:],
                        headers={str(k): str(v) for k, v in said["headers"].items() if str(k) in KEPT_HEADERS},
                        served_model=str(said["served_model"]), host_id=str(said["host_id"]),
                        runtime_class=str(said["runtime_class"]))
        except FileNotFoundError:
            return None
        except (OSError, InvalidTag, ValueError, KeyError, TypeError, AttributeError):
            # Not an answer this key keeps: damaged, cut short, or not the pool's own writing.
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            return None
        return kept  # given again, it is kept no longer for it: its time runs from when it was kept

    def put(self, at: Slot, kept: Kept) -> bool:
        """Keep an answer: sealed, written whole under another name and then given its own, in a
        directory and a file only the owner reads."""
        said = json.dumps({"headers": {k: v for k, v in kept.headers.items() if k in KEPT_HEADERS},
                           "served_model": kept.served_model, "host_id": kept.host_id,
                           "runtime_class": kept.runtime_class}).encode()
        nonce = os.urandom(12)
        sealed = nonce + AESGCM(at.key).encrypt(nonce, len(said).to_bytes(4, "big") + said + kept.body, at.name.encode())
        path = self._path(at.name)
        try:
            os.makedirs(self.directory, exist_ok=True)  # the operator's: made if missing, never changed
            for folder in (self.own, path.parent):
                _own(folder)
            temporary = path.with_name(f".{path.name}.{os.getpid()}.{os.urandom(4).hex()}")
            handle = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with os.fdopen(handle, "wb") as out:
                    out.write(sealed)
                now = self._clock()
                os.utime(temporary, (now, now))
                os.replace(temporary, path)
            except OSError:
                temporary.unlink(missing_ok=True)
                raise
        except OSError:
            return False  # an answer that cannot be kept was still given
        return True

    def sweep(self, ttl_s: float, most_bytes: int, *, force: bool = False) -> int:
        """Remove what is past its time, then the longest unused until the whole is within its
        size. At most once in a while unless forced; returns how many were removed."""
        now = self._clock()
        if not force and now - self._swept < SWEEP_EVERY_S:
            return 0
        self._swept = now
        entries, removed = [], 0
        try:
            # Only the cache's own folders, by name, and never one that is a link elsewhere.
            folders = [d for d in self.own.iterdir() if _FOLDER.match(d.name) and d.is_dir() and not d.is_symlink()]
        except OSError:
            return 0
        for folder in folders:
            try:
                files = list(folder.iterdir())
            except OSError:
                continue
            for file in files:
                # Only an entry, or one half-written: nothing else there is the cache's to remove.
                if not (_ENTRY.match(file.name) or _TEMPORARY.match(file.name)):
                    continue
                try:
                    state = file.lstat()
                except OSError:
                    continue
                if not stat.S_ISREG(state.st_mode):
                    continue
                # A half-written file left by a router that stopped is past its time too, in a while.
                if now - state.st_mtime > ttl_s:
                    removed += _removed(file)
                else:
                    entries.append((state.st_mtime, state.st_size, file))
        total = sum(size for _, size, _ in entries)
        for _, size, file in sorted(entries, key=lambda entry: entry[0]):
            if total <= most_bytes:
                break
            removed += _removed(file)
            total -= size
        return removed

    def clear(self) -> int:
        """Remove every entry: what the operator asks for by turning the cache off."""
        return self.sweep(ttl_s=-1.0, most_bytes=0, force=True)


def _own(folder: Path) -> None:
    """A directory of this user's alone: owner-only from the moment it exists on POSIX; on Windows
    it takes the permissions of where it is made, as every folder the pool makes there (D163). One
    that is another user's, or no directory, is refused: nothing is kept in it."""
    if os.name != "nt":
        os.makedirs(folder, mode=0o700, exist_ok=True)
    else:
        folder.mkdir(parents=True, exist_ok=True)
    found = os.lstat(folder)
    if not stat.S_ISDIR(found.st_mode) or (hasattr(os, "getuid") and found.st_uid != os.getuid()):
        raise OSError(f"{folder} is not a directory of this user's")
    if os.name != "nt":
        os.chmod(folder, 0o700)


def _removed(file: Path) -> int:
    try:
        file.unlink()
        return 1
    except OSError:
        return 0


def catalog_build(variants: Any) -> str:
    """What a model's builds are, as one word: a change to any of them is another word, so an
    answer kept from the builds of before is never given for the builds of now."""
    return hashlib.sha256(json.dumps(variants, sort_keys=True, default=str).encode()).hexdigest()
