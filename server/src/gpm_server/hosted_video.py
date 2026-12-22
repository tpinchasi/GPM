"""A clip made by a hosted API (S25 §4, D340): what the job runner asks of any hosted engine
that makes clips, and the money of it.

A hosted API makes a clip as a long-running operation of its own: one request starts it and names it,
asking by that name says how it is going, and once it is done its answer holds the clip. The engine
translates both ways (its `video_*` members, plugin-interfaces.md); this module holds the shapes they
share, and the hold a job is started under and what it is charged (D166). Nothing here touches a
network.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Optional

from . import media

#: What an operation is now, as the runner reads it: still being made, made, failed, cancelled, or
#: something a clip's operation never is (waiting on the caller, cut short) — which fails its job.
RUNNING, DONE, FAILED, CANCELLED, OTHER = "running", "done", "failed", "cancelled", "other"
#: What a provider's refusal, or a failed operation, means for the job (`video_refusal`,
#: `video_failure`): busy — started again later, untried; out of money — the host is taken out and
#: the job waits for another; no access — this key may not use this model, said in words and never
#: retried; transient — the provider's own fault, started again as a lost host's job is; refused — the
#: job's own, failed with the provider's words; content refused — its safety system would not make it
#: (D383), failed `content_refused` with the provider's words, final and never held against the host.
BUSY, OUT_OF_FUNDS, NO_ACCESS, TRANSIENT, REFUSED = "busy", "out_of_funds", "no_access", "transient", "refused"
CONTENT_REFUSED = "content_refused"
#: The thinking a clip is held for, in tokens at the build's `output` price: the model plans a clip in
#: words before it makes it, and bills that as output (unverified bound; charged at what it says).
THINKING_PER_CLIP = 8192
#: Bytes of a prompt taken for a token, at most: the router's rule for a chat request's body (D166).
BYTES_PER_TOKEN = 3
#: A provider's error code, as the pool repeats it: a word of letters and `_` — never its message,
#: which may repeat the prompt (D259 (4)).
_CODE = re.compile(r"[A-Za-z][A-Za-z_]{0,63}")
_CODE_IN_BODY = re.compile(rb'"code"\s*:\s*"([A-Za-z][A-Za-z_]{0,63})"|"status"\s*:\s*"([A-Z][A-Z_]{0,63})"')


@dataclasses.dataclass(frozen=True)
class Limits:
    """What a hosted engine's clips may be asked as, read before a job is written (D141): the sizes
    it makes (`WIDTHxHEIGHT`) and the one asked where a job names none; the shortest and longest
    clip; the frames a second it makes them at (the provider's, never the pool's `videos.fps`); the
    job's fields its translation carries besides `model` and `prompt`; and how many reference pictures
    it takes, and whether with a picture to start from."""

    sizes: frozenset[str]
    default_size: str
    least_seconds: int
    most_seconds: int
    fps: int
    takes: frozenset[str]
    most_references: int = 0
    picture_with_references: bool = False


@dataclasses.dataclass(frozen=True)
class Usage:
    """What an operation says it used: its input; its thinking and any words it wrote, billed at the
    output price; and the clip's own tokens (its pictures and sound), priced by the second instead.
    `by_kind`: whether it said its output by kind — without that, its clip's tokens cannot be told
    from its words, and only its thinking said apart is counted as thinking."""

    input_tokens: int
    thinking_tokens: int
    clip_tokens: int
    by_kind: bool = True


@dataclasses.dataclass(frozen=True)
class Operation:
    """A provider's answer about its operation, read: its name; what it is now; the clip, as base64;
    its media type; its usage where it says; and, for one that failed, its errors, each
    `(code, message)`."""

    name: Optional[str]
    state: str
    clip: Optional[str] = None
    media_type: Optional[str] = None
    usage: Optional[Usage] = None
    errors: tuple[tuple[str, str], ...] = ()


@dataclasses.dataclass(frozen=True)
class Held:
    """A job's worst case, in parts (D166): the clip's seconds at its size's rate, its prompt and
    pictures as input, and its thinking."""

    clip: float
    input: float
    thinking: float

    @property
    def total(self) -> float:
        return self.clip + self.input + self.thinking


def code_of(code: Any) -> Optional[str]:
    """A provider's error code, lower-cased, where it is one plain word; else None."""
    return code.lower() if isinstance(code, str) and _CODE.fullmatch(code) else None


def code_in(body: bytes) -> Optional[str]:
    """The code of a provider's error answer (`error.code`, else `error.status`), or None."""
    found = _CODE_IN_BODY.search(body[:65536])
    return code_of((found.group(1) or found.group(2)).decode()) if found is not None else None


def codes_of(errors: tuple[tuple[str, str], ...]) -> str:
    """A failed operation's error codes, in the pool's words: never their messages."""
    codes = sorted({c for c in (code_of(code) for code, _ in errors) if c is not None})
    return ", ".join(codes) if codes else "no code"


def short_side(size: str) -> int:
    width, _, height = size.partition("x")
    return min(int(width), int(height))


def worst_case(price: Any, seconds: int, size: str, prompt: str, pictures: int) -> Optional[Held]:
    """What a clip asked so could cost at most at this price, or None where the price names no rate
    for its size: every second at its size's rate; the prompt counted as a chat request's body is (a
    token for every `BYTES_PER_TOKEN` bytes, D166), and each picture sent at the most any provider
    counts one (`media.MOST_TOKENS_PER_PICTURE_IN`), as input; and `THINKING_PER_CLIP` of thinking at
    the output price."""
    rate = price.video_rate(short_side(size))
    if rate is None:
        return None
    tokens_in = len(prompt.encode("utf-8")) // BYTES_PER_TOKEN + 1 + pictures * media.MOST_TOKENS_PER_PICTURE_IN
    return Held(clip=seconds * rate, input=price.most_for_input(tokens_in),
                thinking=price.of(0, 0, THINKING_PER_CLIP))


def cost(price: Any, held: Held, *, size: str, seconds: int, made: bool, usage: Optional[Usage]) -> float:
    """What a job's operation is charged, never more than its hold (`held.total`).

    Its clip: one made is charged the `seconds` asked at its size's rate — what the provider bills,
    for the `duration` it was asked, whatever length its file says. One not made, nothing where the
    provider says by kind that it made no clip's tokens, else its seconds as held. Its input and
    thinking: at what the provider says it used, else as held. A job that made no clip and of which
    the provider says nothing is charged its whole hold: what it cost cannot be known, and D166
    never charges less."""
    if not made and usage is None:
        return held.total
    if made:
        clip = seconds * (price.video_rate(short_side(size)) or 0.0)
    else:
        clip = 0.0 if usage is not None and usage.by_kind and usage.clip_tokens == 0 else held.clip
    rest = price.of(usage.input_tokens, 0, usage.thinking_tokens) if usage is not None else held.input + held.thinking
    return min(held.total, clip + rest)
