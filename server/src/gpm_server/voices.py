"""Voices an app registers once, with consent, to be spoken in (S24, D253 to D255) — or sends
with each speech request, kept nowhere (D319).

An app sends a short recording of a person who agreed to it, and says so; the pool keeps it and
answers with the voice's id, which later speech requests name. Where the operator turns on
`pool.voices.inline_samples`, an app that keeps its users' recordings itself may instead send the
sample with each speech request (`read_inline`): held to the same checks as a registration, spoken,
and kept nowhere — only how many such requests each app made each UTC day is counted, never what
they carried. That is off unless turned on, by a switch of its own — registering may be off, and
the pool keep no voice at all: each such request clones a voice.

**Sealed under the key that registered it, by construction.** The sample — with the transcript
the app gave — is encrypted (AES-256-GCM) under a key derived (HKDF-SHA256) from the app key the
registration presented and the voice's id; so is the name the app gave it. The pool keeps app
keys only as hashes, so what it keeps cannot be read by anyone who does not hold that key, the
pool's operator included: the operator's list shows who registered what, when, its size and
length, and never what it is. Registration and every use carry the key, so nothing is held
between requests.

**Kept until deleted, never evicted.** The store is the voices' own, not the answer cache's
(D245): no session, no time limit, nothing removed to make room — full, a registration is refused
`507`. A voice goes when its app deletes it, when the operator removes it, or when the key that
registered it no longer reaches anything (revoked, past its time, or its workload ended): sealed
under that key, it could never be opened again. Each voice's row is tied to its workload and to
the hash of the key that registered it, and **outlives the voice**: who registered which voice,
when, with which attestation, and when and why it went.

The files are in a folder of the store's own that is the owner's alone; nothing but a voice's
file, by its id, is ever read, written or removed there.
"""

from __future__ import annotations

import binascii
import dataclasses
import json
import os
import re
import secrets
import stat
import time
from pathlib import Path
from typing import Any, Callable, Optional

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from . import audio_header
from .app_keys import AppKeyStore
from .db import Database
from .engines import multipart
from .keys import fingerprint
from .router.answers import _own
from .workload_store import WorkloadStore

#: Where an app registers, lists and deletes its voices (also under `/w/<name>`).
PATH = "/v1/audio/voices"
#: A voice's id, as OpenAI writes one.
ID = re.compile(r"^voice_[0-9a-f]{32}$")
#: How long a sample may be: under five seconds no model clones a voice well; over a minute is
#: more than any needs, kept for nothing.
MIN_SECONDS, MAX_SECONDS = 5.0, 60.0
MAX_NAME = 64
MAX_TRANSCRIPT = 2000
#: The form's fields: OpenAI's three, and the sample's transcript, which improves cloning.
FIELDS = frozenset({"name", "audio_sample", "consent", "transcript"})
#: How many UTC days of counts of samples sent with speech are kept, today's among them (D319):
#: only today's counts against its cap; older days are pruned as each request is counted, so the
#: table stays small.
INLINE_DAYS_KEPT = 7
#: What the app's statement is recorded as: it said the speaker agreed. The pool cannot know who
#: is speaking; it records who said so.
ATTESTED = "attested"
#: Why a voice went, as its row records it.
BY_APP, BY_OPERATOR, KEY_REVOKED = "app", "operator", "key_revoked"
#: A row whose file was never written — its process stopped between the two: no voice was kept.
NOT_KEPT = "not_kept"
#: The folder, inside the directory the operator names, that is the store's own.
OWN_FOLDER = "v1"
_TEMPORARY = re.compile(r"^\.voice_[0-9a-f]{32}\.\d+\.[0-9a-f]{8}$")
_CONTEXT = b"gpm voices v1"
#: How long a key must be found reaching nothing, sweep after sweep, before its voices go — where
#: nothing says it was revoked: a key in the pool's file or environment, which the router may read
#: a moment before or after the supervisor does. A half-written file, or a row with no file, older
#: than this is swept too.
GRACE_S = 600.0
#: What a name or a transcript may not hold: control characters, line and paragraph separators,
#: and the marks that reorder text as it is shown.
_CONTROLS = frozenset(chr(c) for c in [*range(0x20), *range(0x7F, 0xA0), 0x2028, 0x2029,
                                          *range(0x202A, 0x202F), *range(0x2066, 0x206A)])


class VoiceRefused(Exception):
    """A registration or a deletion that is not done: the status, `error` and `reason` to answer
    with, and fixed English that never repeats what the app sent."""

    def __init__(self, status: int, error: str, reason: str, detail: str):
        super().__init__(detail)
        self.status, self.error, self.reason, self.detail = status, error, reason, detail


@dataclasses.dataclass(frozen=True)
class Registration:
    """A registration's form, read and checked."""

    name: str
    sample: bytes
    transcript: Optional[str]
    facts: audio_header.AudioFacts


@dataclasses.dataclass(frozen=True)
class OpenedVoice:
    """A voice as the speech path uses it (stage 4): the sample as registered — or as the request
    carried it (D319) — and what was read of it. Never logged, and sent nowhere but the engine that
    speaks in it."""

    #: The registered voice's id; None for a sample the request carried, which no id names: it is
    #: never taken for a registered voice, and nothing is derived from it to be kept.
    voice_id: Optional[str]
    sample: bytes
    format: str
    seconds: float
    rate: int
    channels: int
    transcript: Optional[str]


def _bad(reason: str, detail: str) -> VoiceRefused:
    return VoiceRefused(400, "bad_request", reason, detail)


# --- the checks a sample is held to, registered or carried with a request (D253, D319) ---


def _consented(said: bool) -> None:
    """The app's statement that the person speaking agreed: without it, nothing is cloned."""
    if not said:
        raise _bad("consent_required", "a voice is cloned only with consent: true — the app's statement that the "
                                       "person speaking agreed to their voice being used")


def _transcript(transcript: Optional[str]) -> Optional[str]:
    """What the sample says, as the app wrote it: text of at most `MAX_TRANSCRIPT` characters; an
    empty one is none."""
    if transcript is None:
        return None
    transcript = transcript.strip() or None
    if transcript is not None and (len(transcript) > MAX_TRANSCRIPT
                                   or any(c in _CONTROLS and c not in "\n\t" for c in transcript)):
        raise _bad("invalid_field", f"`transcript` is text of at most {MAX_TRANSCRIPT} characters")
    return transcript


def _too_large(most_bytes: int) -> VoiceRefused:
    return VoiceRefused(413, "request_too_large", "sample_too_large",
                        f"the sample is over this pool's {most_bytes / 1_000_000:g} MB for one voice")


def _sample_facts(data: bytes, most_bytes: int) -> audio_header.AudioFacts:
    """The sample, read from its header and never decoded: WAV, FLAC or MP3 of `MIN_SECONDS` to
    `MAX_SECONDS`, at most `most_bytes`."""
    if len(data) > most_bytes:
        raise _too_large(most_bytes)
    try:
        facts = audio_header.read(data)
    except audio_header.AudioRefused as refused:
        raise _bad("bad_audio", refused.why) from None
    if not MIN_SECONDS <= facts.seconds <= MAX_SECONDS:
        raise _bad("sample_length", f"the sample is {facts.seconds:.1f} s; a voice is cloned from "
                                    f"{MIN_SECONDS:g} to {MAX_SECONDS:g} s of speech")
    return facts


def read_inline(voice: dict[str, Any], most_bytes: int) -> OpenedVoice:
    """A voice a speech request carries itself (D319) — `{"audio_sample": "<base64>", "consent":
    true}` and, optionally, `"transcript"`, its shape already checked (`translate.speech_voice`) —
    held to a registration's checks and opened as a registered voice is, or `VoiceRefused`.
    `consent` is JSON's `true` and nothing else; the sample is standard base64, strictly — no
    spaces, no line breaks, no address — its size bounded before it is decoded. Nothing of it is
    kept: no id names it, and nothing is derived from it."""
    _consented(voice.get("consent") is True)
    transcript = voice.get("transcript")
    if transcript is not None and not isinstance(transcript, str):
        raise _bad("invalid_field", f"`transcript` is text of at most {MAX_TRANSCRIPT} characters")
    transcript = _transcript(transcript)
    encoded = voice.get("audio_sample")
    if not isinstance(encoded, str):
        raise _bad("bad_audio", "`audio_sample` is the recording's bytes as standard base64")
    # What it decodes to, known from its length before anything is decoded (4 characters a 3 bytes).
    if len(encoded) // 4 * 3 - encoded[-2:].count("=") > most_bytes:
        raise _too_large(most_bytes)
    try:
        data = binascii.a2b_base64(encoded.encode("ascii"), strict_mode=True)
    except (binascii.Error, UnicodeEncodeError, ValueError):
        raise _bad("bad_audio", "`audio_sample` is the recording's bytes as standard base64, with no spaces, line "
                                "breaks or address before it") from None
    facts = _sample_facts(data, most_bytes)
    return OpenedVoice(voice_id=None, sample=data, format=facts.format, seconds=facts.seconds, rate=facts.rate,
                       channels=facts.channels, transcript=transcript)


def read_form(content_type: str, body: bytes, most_bytes: int) -> Registration:
    """A registration's `multipart/form-data`, read strictly (D144's reader) — or `VoiceRefused`.

    `name`, `audio_sample` (a file: WAV, FLAC or MP3, `MIN_SECONDS` to `MAX_SECONDS` long, as its
    header says), `consent` (`true`: the registering app's statement that the speaker agreed) and,
    optionally, `transcript`: what the sample says. Any other field is refused, not ignored."""
    try:
        parts = multipart.parse(content_type, body, max_parts=len(FIELDS))
    except multipart.BadUpload as bad:
        raise _bad("bad_upload", f"the registration could not be read as one clean form: {bad.why}") from None
    if any(part.name not in FIELDS for part in parts):
        raise _bad("unknown_field", "the form carries a field the pool does not read: it reads name, audio_sample, "
                                    "consent and transcript")
    try:
        name, consent = multipart.field(parts, "name"), multipart.field(parts, "consent")
        transcript = multipart.field(parts, "transcript")
    except multipart.BadUpload as bad:
        raise _bad("bad_upload", f"the registration could not be read as one clean form: {bad.why}") from None
    _consented((consent or "").strip().lower() == "true")
    name = (name or "").strip()
    if not 1 <= len(name) <= MAX_NAME or any(c in _CONTROLS for c in name):
        raise _bad("invalid_field", f"`name` is one line of text, 1 to {MAX_NAME} characters")
    transcript = _transcript(transcript)
    sample = next((part for part in parts if part.name == "audio_sample"), None)
    if sample is None or sample.filename is None:
        raise _bad("sample_missing", "`audio_sample` is the recording, sent as a file of the form")
    facts = _sample_facts(sample.data, most_bytes)
    return Registration(name=name, sample=sample.data, transcript=transcript, facts=facts)


# --- sealing ---


def _key(token: str, voice_id: str) -> bytes:
    """The voice's key: derived from the app key presented and the voice's id, no session in it."""
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=_CONTEXT,
                info=voice_id.encode()).derive(token.encode("utf-8", "surrogateescape"))


def _seal(key: bytes, what: bytes, data: bytes, voice_id: str) -> bytes:
    nonce = os.urandom(12)
    return nonce + AESGCM(key).encrypt(nonce, data, what + b"\0" + voice_id.encode())


def _open(key: bytes, what: bytes, sealed: bytes, voice_id: str) -> bytes:
    return AESGCM(key).decrypt(sealed[:12], sealed[12:], what + b"\0" + voice_id.encode())


def directory_for(directory: Optional[str], database_path: Path) -> Path:
    """Where the voices are kept: the directory the operator names, else `voices/` beside the
    pool's database — the same for the router and the supervisor, which share that database."""
    return Path(directory).expanduser() if directory else Path(database_path).parent / "voices"


def _owner(workload: Optional[str], app: Optional[str]) -> tuple[str, str]:
    return workload or "", app or ""


def _utc_day(when: float, ago: int = 0) -> str:
    """The UTC day `when` falls on, or the one `ago` days before it, as `YYYY-MM-DD`."""
    return time.strftime("%Y-%m-%d", time.gmtime(when - ago * 86_400))


class VoiceStore:
    """The voices' rows in the pool's database, and their sealed samples in a folder of their own;
    and how many speech requests each app sent a sample with, each UTC day (D319) — counts alone.
    Every method does I/O: the router calls them off its event loop."""

    def __init__(self, database: Database, directory: Path, clock: Callable[[], float] = time.time):
        self.db, self.directory, self._clock = database, Path(directory), clock
        self.own = self.directory / OWN_FOLDER

    def _path(self, voice_id: str) -> Path:
        if not ID.fullmatch(voice_id):
            raise ValueError("not a voice's id")
        return self.own / voice_id

    # --- an app's own ---

    def register(self, token: str, workload: Optional[str], app: Optional[str], form: Registration,
                 settings: Any) -> dict[str, Any]:
        """Keep a voice for the key presented: sealed, counted against its app's caps and the
        store's — all in one transaction, so two registrations at once never both pass a cap —
        and only then written. A cap reached refuses; nothing is ever removed to make room."""
        voice_id = f"voice_{secrets.token_hex(16)}"
        key = _key(token, voice_id)
        said = json.dumps({"format": form.facts.format, "seconds": form.facts.seconds, "rate": form.facts.rate,
                           "channels": form.facts.channels, "transcript": form.transcript}).encode()
        sealed = _seal(key, b"sample", len(said).to_bytes(4, "big") + said + form.sample, voice_id)
        name_sealed = _seal(key, b"name", form.name.encode(), voice_id)
        owner, now = _owner(workload, app), self._clock()
        with self.db.transaction() as conn:
            count, used = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(bytes), 0) FROM voices WHERE workload = ? AND app = ? AND deleted_at IS NULL",
                owner).fetchone()
            if count >= settings.max_per_app:
                raise VoiceRefused(507, "insufficient_storage", "app_voices_full",
                                   f"this app keeps {count} voices, its most on this pool; delete one to register another")
            made_today = conn.execute(
                "SELECT COUNT(*) FROM voices WHERE workload = ? AND app = ? AND created_at > ?",
                (*owner, now - 86_400)).fetchone()[0]
            if made_today >= settings.max_registrations_per_day:
                # Every registration leaves its row for good: deleting and registering again in a
                # loop must not grow the pool's database without end.
                raise VoiceRefused(429, "too_many_requests", "registrations_per_day",
                                   f"this app registered {made_today} voices in the last 24 hours, its most on this "
                                   "pool; register again later")
            if used + len(sealed) > settings.max_mb_per_app * 1_000_000:
                raise VoiceRefused(507, "insufficient_storage", "app_voices_full",
                                   f"this app's voices would pass its {settings.max_mb_per_app:g} MB on this pool; "
                                   "delete one to register another")
            total = conn.execute("SELECT COALESCE(SUM(bytes), 0) FROM voices WHERE deleted_at IS NULL").fetchone()[0]
            if total + len(sealed) > settings.max_mb * 1_000_000:
                raise VoiceRefused(507, "insufficient_storage", "store_full",
                                   "the pool's store of voices is full; nothing is removed to make room")
            conn.execute(
                "INSERT INTO voices (voice_id, workload, app, key_hash, name_sealed, bytes, seconds, format, consent, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (voice_id, *owner, fingerprint(token), name_sealed, len(sealed), form.facts.seconds, form.facts.format,
                 ATTESTED, now))
        try:
            self._write(voice_id, sealed)
        except OSError:
            # Never registered: no voice, and no attestation of one.
            self.db.execute("DELETE FROM voices WHERE voice_id = ?", (voice_id,))
            raise VoiceRefused(507, "insufficient_storage", "store_unwritable",
                               "the pool could not keep the sample; nothing was kept") from None
        return _view(voice_id, form.name, now, form.facts.seconds, len(sealed))

    def mine(self, token: str, workload: Optional[str]) -> list[dict[str, Any]]:
        """The voices this key registered, with the names it gave them — opened with its key."""
        rows = self.db.query(
            "SELECT voice_id, name_sealed, created_at, seconds, bytes FROM voices "
            "WHERE key_hash = ? AND workload = ? AND deleted_at IS NULL ORDER BY created_at",
            (fingerprint(token), workload or ""))
        found = []
        for row in rows:
            try:
                name: Optional[str] = _open(_key(token, row["voice_id"]), b"name", row["name_sealed"],
                                            row["voice_id"]).decode()
            except (InvalidTag, ValueError, TypeError):
                name = None
            found.append(_view(row["voice_id"], name, row["created_at"], row["seconds"], row["bytes"]))
        return found

    def delete_mine(self, token: str, workload: Optional[str], voice_id: str) -> bool:
        """Delete a voice this key registered; False where it registered none by that id."""
        if not ID.fullmatch(voice_id or ""):
            return False
        return self._remove(voice_id, BY_APP, "AND key_hash = ? AND workload = ?", (fingerprint(token), workload or ""))

    def open(self, token: str, workload: Optional[str], voice_id: str) -> Optional[OpenedVoice]:
        """The voice this key registered by that id, opened — what the speech path speaks in. None
        where this key registered none, it was deleted, or what is kept does not open with it."""
        if not ID.fullmatch(voice_id or ""):
            return None
        rows = self.db.query("SELECT 1 FROM voices WHERE voice_id = ? AND key_hash = ? AND workload = ? "
                             "AND deleted_at IS NULL", (voice_id, fingerprint(token), workload or ""))
        if not rows:
            return None
        try:
            opened = _open(_key(token, voice_id), b"sample", self._path(voice_id).read_bytes(), voice_id)
            length = int.from_bytes(opened[:4], "big")
            said = json.loads(opened[4:4 + length])
            return OpenedVoice(voice_id=voice_id, sample=opened[4 + length:], format=str(said["format"]),
                               seconds=float(said["seconds"]), rate=int(said["rate"]), channels=int(said["channels"]),
                               transcript=said.get("transcript"))
        except (OSError, InvalidTag, ValueError, KeyError, TypeError):
            return None

    # --- samples sent with speech: counted, never kept (D319) ---

    def count_inline(self, workload: Optional[str], app: Optional[str], most_per_day: int) -> str:
        """Count one speech request that carries its sample against its app's UTC day — the app as
        registrations count it: a named key's app, the configured app key, or a workload — or
        `VoiceRefused` (`429`) once it has made `most_per_day`. Checked and counted in one
        `BEGIN IMMEDIATE` transaction, so two requests at once never both pass the cap, across
        processes too; days older than `INLINE_DAYS_KEPT` are pruned in the same one. Nothing of
        the request is written but the count. Answers the day it was counted on, to give it back
        by (`uncount_inline`)."""
        now = self._clock()
        day, owner = _utc_day(now), _owner(workload, app)
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM inline_voice_days WHERE day < ?", (_utc_day(now, ago=INLINE_DAYS_KEPT - 1),))
            row = conn.execute("SELECT requests FROM inline_voice_days WHERE workload = ? AND app = ? AND day = ?",
                               (*owner, day)).fetchone()
            made = row[0] if row is not None else 0
            if made >= most_per_day:
                raise VoiceRefused(429, "too_many_requests", "inline_samples_per_day",
                                   f"this app sent a voice's sample with {made} speech requests today (UTC), its most "
                                   "on this pool (pool.voices.max_inline_per_day); send more tomorrow, or speak in "
                                   "a voice registered once")
            conn.execute("INSERT INTO inline_voice_days (workload, app, day, requests) VALUES (?, ?, ?, 1) "
                         "ON CONFLICT (workload, app, day) DO UPDATE SET requests = requests + 1", (*owner, day))
        return day

    def uncount_inline(self, workload: Optional[str], app: Optional[str], day: str) -> None:
        """Give back one count, on the day it was taken: a request counted that no engine was asked
        to speak — turned away for want of a host, or its caller gone while it waited. An app's
        client that waits out a `503` and asks again is counted once, not each time."""
        self.db.execute("UPDATE inline_voice_days SET requests = requests - 1 "
                        "WHERE workload = ? AND app = ? AND day = ? AND requests > 0", (*_owner(workload, app), day))

    def prune_inline(self) -> None:
        """Drop the counts of days past those kept: as each request is counted, and by the
        supervisor's sweep, so they go even while no app sends a sample."""
        self.db.execute("DELETE FROM inline_voice_days WHERE day < ?",
                        (_utc_day(self._clock(), ago=INLINE_DAYS_KEPT - 1),))

    def inline_today(self) -> list[dict[str, Any]]:
        """How many speech requests each app sent a sample with today (UTC): counts alone."""
        rows = self.db.query("SELECT workload, app, requests FROM inline_voice_days WHERE day = ? AND requests > 0 "
                             "ORDER BY workload, app", (_utc_day(self._clock()),))
        return [{"workload": r["workload"] or None, "app": r["app"] or None, "requests": r["requests"]} for r in rows]

    # --- the operator's ---

    def listed(self, include_deleted: bool = False, limit: int = 1000) -> list[dict[str, Any]]:
        """The newest `limit` voices by app, size, length and date — never a name, a sample or a
        key's hash. With `include_deleted`, the rows of voices gone too: who attested what, and why
        it went."""
        rows = self.db.query(
            "SELECT voice_id, workload, app, bytes, seconds, format, consent, created_at, deleted_at, deleted_why "
            "FROM voices" + ("" if include_deleted else " WHERE deleted_at IS NULL")
            + " ORDER BY created_at DESC LIMIT ?", (max(1, int(limit)),))
        return [{"id": r["voice_id"], "workload": r["workload"] or None, "app": r["app"] or None, "bytes": r["bytes"],
                 "seconds": r["seconds"], "format": r["format"], "consent": r["consent"], "created_at": r["created_at"],
                 "deleted_at": r["deleted_at"], "deleted_why": r["deleted_why"]} for r in rows]

    def usage(self) -> dict[str, Any]:
        """How many voices are kept and what they take, in all and by app."""
        rows = self.db.query("SELECT workload, app, COUNT(*) AS n, COALESCE(SUM(bytes), 0) AS b FROM voices "
                             "WHERE deleted_at IS NULL GROUP BY workload, app ORDER BY workload, app")
        return {"voices": sum(r["n"] for r in rows), "bytes": sum(r["b"] for r in rows),
                "by_app": [{"workload": r["workload"] or None, "app": r["app"] or None, "voices": r["n"],
                            "bytes": r["b"]} for r in rows]}

    def remove(self, voice_id: str, why: str = BY_OPERATOR) -> bool:
        """Remove a voice, whoever registered it; False where none by that id is kept."""
        return ID.fullmatch(voice_id or "") is not None and self._remove(voice_id, why, "", ())

    def forget_keys(self, key_hashes: set[str]) -> list[str]:
        """Remove every voice registered by one of these keys — revoked: what is sealed under them
        can never be opened again."""
        if not key_hashes:
            return []
        marks = ",".join("?" * len(key_hashes))
        rows = self.db.query(f"SELECT voice_id FROM voices WHERE deleted_at IS NULL AND key_hash IN ({marks})",
                             tuple(key_hashes))
        return [r["voice_id"] for r in rows if self._remove(r["voice_id"], KEY_REVOKED, "", ())]

    def forget_unreached(self, reaching: set[str], revoked: set[str]) -> list[str]:
        """Remove every voice whose key reaches nothing now. `revoked` are keys the pool's database
        says are gone — a named key revoked, a workload's key past its time or its workload ended:
        their voices go at once. A key in neither set — one of the pool's file or environment, no
        longer there — is marked, and its voices go once it has reached nothing for `GRACE_S`: a
        key the router read a moment before the supervisor, or a key file caught being rewritten,
        is found again before then and loses nothing. `reaching` empty is a failed read: nothing
        is judged."""
        if not reaching:
            return []
        now, gone = self._clock(), []
        rows = self.db.query("SELECT voice_id, key_hash, unreached_since FROM voices WHERE deleted_at IS NULL")
        for row in rows:
            if row["key_hash"] in reaching:
                if row["unreached_since"] is not None:
                    self.db.execute("UPDATE voices SET unreached_since = NULL WHERE voice_id = ?", (row["voice_id"],))
                continue
            if row["key_hash"] not in revoked:
                since = row["unreached_since"]
                if since is None:
                    since = now
                    self.db.execute("UPDATE voices SET unreached_since = ? WHERE voice_id = ? AND deleted_at IS NULL",
                                    (now, row["voice_id"]))
                if now - since < GRACE_S:
                    continue
            if self._remove(row["voice_id"], KEY_REVOKED, "", ()):
                gone.append(row["voice_id"])
        return gone

    def sweep(self) -> int:
        """Remove files no kept voice owns — one whose removal failed, or written as its voice was
        removed — and half-written files older than `GRACE_S`. The files are listed before the
        voices are read: a voice's row is always written before its file, so a file listed whose
        voice is not kept is never one being registered."""
        removed, now = 0, self._clock()
        try:
            files = list(self.own.iterdir())
        except OSError:
            files = []
        rows = self.db.query("SELECT voice_id, created_at FROM voices WHERE deleted_at IS NULL")
        kept = {r["voice_id"] for r in rows}
        named = {f.name for f in files}
        for row in rows:
            # A row whose file was never written: its process stopped between the two. Read after the
            # files are listed, and older than the grace, so a registration still writing is never one.
            if (row["voice_id"] not in named and now - row["created_at"] > GRACE_S
                    and not self._path(row["voice_id"]).exists()):
                self._remove(row["voice_id"], NOT_KEPT, "", ())
        for file in files:
            if ID.fullmatch(file.name):
                if file.name in kept:
                    continue
            elif not _TEMPORARY.fullmatch(file.name):
                continue  # nothing else there is the store's to remove
            try:
                found = file.lstat()
                if not stat.S_ISREG(found.st_mode):
                    continue
                if _TEMPORARY.fullmatch(file.name) and now - found.st_mtime < GRACE_S:
                    continue
                file.unlink()
                removed += 1
            except OSError:
                continue
        return removed

    # --- underneath ---

    def _remove(self, voice_id: str, why: str, where: str, params: tuple) -> bool:
        """Mark a voice gone — its row kept, its sealed name dropped — then remove its file. A file
        whose removal fails is swept later: no kept voice owns it."""
        with self.db.transaction() as conn:
            done = conn.execute(
                "UPDATE voices SET deleted_at = ?, deleted_why = ?, name_sealed = NULL "
                f"WHERE voice_id = ? AND deleted_at IS NULL {where}",
                (self._clock(), why, voice_id, *params)).rowcount
        if done:
            try:
                self._path(voice_id).unlink(missing_ok=True)
            except OSError:
                pass
        return bool(done)

    def _write(self, voice_id: str, sealed: bytes) -> None:
        """Written whole under another name and then given its own, in a folder and a file only
        the owner reads."""
        os.makedirs(self.directory, exist_ok=True)  # the operator's: made if missing, never changed
        _own(self.own)
        path = self._path(voice_id)
        temporary = path.with_name(f".{voice_id}.{os.getpid()}.{os.urandom(4).hex()}")
        handle = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(handle, "wb") as out:
                out.write(sealed)
            os.replace(temporary, path)
        except OSError:
            temporary.unlink(missing_ok=True)
            raise


def _view(voice_id: str, name: Optional[str], created_at: float, seconds: float, size: int) -> dict[str, Any]:
    """A voice as its app sees it: OpenAI's shape, with its length and size."""
    return {"id": voice_id, "object": "audio.voice", "name": name, "created_at": int(created_at),
            "seconds": round(seconds, 2), "bytes": size}


def reaching_keys(config: Any, database: Database) -> set[str]:
    """Every key hash that reaches something now: the configured app keys, every named app key not
    revoked, and every workload key not past its time whose workload has not ended. Raises where
    any cannot be read — a voice is never judged against a part of them."""
    return (set(config.auth.app_hashes()) | set(AppKeyStore(database).usable_hashes())
            | WorkloadStore(database).live_key_hashes())


def revoked_keys(database: Database) -> set[str]:
    """Every key hash the pool's database says is gone: a named app key revoked, a workload key
    past its time or of a workload ended. Their voices go without waiting (D255)."""
    rows = database.query("SELECT hashed FROM app_keys WHERE revoked_at IS NOT NULL")
    return {r["hashed"] for r in rows} | WorkloadStore(database).dead_key_hashes()
