"""`X-GPM-Tag` — what an app attributes one request to (D370).

An app that serves several customers of its own names, on each request, which of them it is for:
an opaque label of its own choosing that the pool keeps on the request's log row — and on a video
job's row, so the job's later charges carry it — and groups stats and spending by. It is
**attribution only**: nothing reads it to choose a host, keep an answer, hold a budget or admit a
request, and it never reaches an engine (no `X-GPM-` header does).

Its value is 1 to 64 characters of letters, digits and `. _ : = @ -`, so an app's own scheme —
`tenant=42`, `org:acme`, `user@example` — fits as it is, and nothing that could be read as markup,
a path or another header does. Sent twice, which one counts would be a guess: refused, as a
value outside the rule is.
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

HEADER = "X-GPM-Tag"
MOST = 64
_TAG = re.compile(r"[A-Za-z0-9._:=@-]{1,%d}" % MOST)
RULE = f"1 to {MOST} characters of letters, digits and . _ : = @ -"


class BadTag(ValueError):
    """The header is not one tag the pool keeps: said in words naming it."""


def read(values: Sequence[str]) -> Optional[str]:
    """The request's tag from every `X-GPM-Tag` it sent — None where it sent none — or `BadTag`."""
    if not values:
        return None
    if len(values) > 1:
        raise BadTag(f"`{HEADER}` is sent more than once; send it once")
    value = values[0]
    if not _TAG.fullmatch(value):
        raise BadTag(f"`{HEADER}` is {RULE}")
    return value


def well_formed(value: object) -> bool:
    """Whether `value` is text the rule allows: what a video job's `client_ref` is held to as well
    (D387), so an app's own labels fit both."""
    return isinstance(value, str) and _TAG.fullmatch(value) is not None
