"""A provider's refusal on content grounds, told apart from every other (D383).

A hosted API that will not make a picture or a clip because of what it shows says so in its own
words, each differently: OpenAI with a `400` whose error code is `moderation_blocked` (older picture
APIs: `content_policy_violation`); Gemini's `generateContent` with a `200` that carries no picture
and a safety-family `finishReason`, or a `promptFeedback.blockReason` and no candidate at all; its
Interactions API with an error code of its "generation blocked" family, on the start or on a failed
operation. Each is read here into one `ContentRefusal`, which the router answers as its own
`422 content_refused` and a video job ends with as its error code.

Which words count is closed and argued in D383: a refusal the pool says is the content's is final —
never tried on another host or model, never counted against the provider — so only words that name
a policy are read so. `NO_IMAGE`, `IMAGE_OTHER`, `OTHER` (as a finish reason), `LANGUAGE`,
`MALFORMED_*` and the tool-call ones are not: they say the model did not, not that it would not.

Everything here is on the request path: parsing, no I/O.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Optional

#: The reason, and the video job's error code, the pool says a content refusal with; and the class
#: of error its envelope's `error` says, as every envelope's names its status's class.
REASON = "content_refused"
ERROR = "unprocessable_content"
#: The HTTP status a refused picture request is answered with: the request was understood and is
#: well formed (not a `400`), and no wait changes it (not a `429` or `503`).
STATUS = 422

#: OpenAI's codes (`error.code`, else `error.type`) for a request its safety system refused.
OPENAI_CODES = frozenset({"moderation_blocked", "content_policy_violation"})
#: Gemini's finish reasons that say a candidate was stopped for what it holds, and the stage each
#: says it was stopped at: `output` only for the picture ones, which name the picture drawn; the
#: others do not say whether the prompt or the answer was refused (a `PROHIBITED_CONTENT` with no
#: output token was a refused prompt, seen live), so None.
GEMINI_FINISH: dict[str, Optional[str]] = {
    "SAFETY": None, "PROHIBITED_CONTENT": None, "BLOCKLIST": None, "SPII": None, "RECITATION": None,
    "IMAGE_SAFETY": "output", "IMAGE_PROHIBITED_CONTENT": "output", "IMAGE_RECITATION": "output",
}
#: The Interactions API's "generation blocked" codes that name a policy (its error reference):
#: `language` (an unsupported language) and `image_other` (no reason given) are left out.
INTERACTIONS_CODES = frozenset({"safety", "recitation", "prohibited_content", "spii", "blocklist", "image_safety",
                                "image_prohibited_content", "image_recitation", "content_blocked"})
#: The most of a provider's message, and of its categories, repeated.
_MOST_WORDS = 500
_MOST_CATEGORIES = 16


@dataclasses.dataclass(frozen=True)
class ContentRefusal:
    """A refusal on content grounds: the provider's own word for it (`moderation_blocked`,
    `IMAGE_SAFETY`), its message where it gave one, the stage it refused at — `input` (what was
    sent) or `output` (what was made) — and the categories it named, each None where unsaid."""

    code: str
    message: str = ""
    stage: Optional[str] = None
    categories: Optional[tuple[str, ...]] = None

    def detail(self) -> str:
        said = f": {self.message}" if self.message else ""
        return f"the provider refused it on content grounds ({self.code}){said}"


def _stage(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    lowered = value.lower()
    if "input" in lowered or "prompt" in lowered:
        return "input"
    if "output" in lowered:
        return "output"
    return None


def _categories(value: Any) -> Optional[tuple[str, ...]]:
    """A provider's categories as plain strings: a list of words, or of objects naming one
    (`category`), or a mapping of each to whether it was flagged (only the flagged kept)."""
    found: list[str] = []
    if isinstance(value, dict):
        found = [str(k) for k, flagged in value.items() if flagged is True]
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, str):
                found.append(item)
            elif isinstance(item, dict) and isinstance(item.get("category"), str):
                found.append(item["category"])
    words = tuple(dict.fromkeys(w[:100] for w in found if w))[:_MOST_CATEGORIES]
    return words or None


def _words(value: Any) -> str:
    return " ".join(value.split())[:_MOST_WORDS] if isinstance(value, str) else ""


def from_openai(body: bytes) -> Optional[ContentRefusal]:
    """An OpenAI-shaped error answer that says the request was refused by the provider's safety
    system — `error.code` (else `error.type`) one of `OPENAI_CODES` — with its `moderation_details`
    where it gives them; None for any other answer."""
    try:
        parsed = json.loads(body[:65536])
    except (ValueError, RecursionError):
        return None
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        parsed = parsed[0]
    error = parsed.get("error") if isinstance(parsed, dict) else None
    if not isinstance(error, dict):
        return None
    code = next((c for c in (error.get("code"), error.get("type")) if isinstance(c, str) and c in OPENAI_CODES), None)
    if code is None:
        return None
    details = error.get("moderation_details")
    if not isinstance(details, dict):
        details = parsed.get("moderation_details") if isinstance(parsed.get("moderation_details"), dict) else {}
    return ContentRefusal(code=code, message=_words(error.get("message")),
                          stage=_stage(details.get("moderation_stage")),
                          categories=_categories(details.get("categories")))


def _blocked_ratings(ratings: Any) -> Optional[tuple[str, ...]]:
    if not isinstance(ratings, list):
        return None
    return _categories([r for r in ratings if isinstance(r, dict) and r.get("blocked") is True])


def from_gemini_picture(answer: Any) -> Optional[ContentRefusal]:
    """A Gemini `generateContent` answer for a picture that holds none because of what was asked or
    made: its prompt blocked (`promptFeedback.blockReason`, any — Google: "the prompt should be
    rephrased"), stage `input`; or its first candidate finished for a reason in `GEMINI_FINISH`, at
    the stage that reason says (`output` for a picture's, else unknown). The categories are the safety ratings it says blocked. None where it holds a
    picture, or finished for any other reason (`NO_IMAGE`, `IMAGE_OTHER`, `OTHER`, …)."""
    if not isinstance(answer, dict):
        return None
    candidates = answer.get("candidates") or []
    first = candidates[0] if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict) else None
    if first is not None:
        content = first.get("content") if isinstance(first.get("content"), dict) else {}
        for part in content.get("parts") or []:
            if (isinstance(part, dict) and not part.get("thought") and isinstance(part.get("inlineData"), dict)
                    and str(part["inlineData"].get("mimeType", "")).startswith("image/")):
                return None  # a picture was made: whatever its finish says, it is answered
        reason = first.get("finishReason")
        if isinstance(reason, str) and reason in GEMINI_FINISH:
            return ContentRefusal(code=reason, message=_words(first.get("finishMessage")), stage=GEMINI_FINISH[reason],
                                  categories=_blocked_ratings(first.get("safetyRatings")))
        return None
    feedback = answer.get("promptFeedback")
    reason = feedback.get("blockReason") if isinstance(feedback, dict) else None
    if isinstance(reason, str) and reason and reason != "BLOCK_REASON_UNSPECIFIED":
        return ContentRefusal(code=reason, message=_words(feedback.get("blockReasonMessage")), stage="input",
                              categories=_blocked_ratings(feedback.get("safetyRatings")))
    return None


def is_interactions_code(code: str) -> bool:
    """Whether an Interactions API error code (lower-cased) names a policy that blocked it."""
    return code in INTERACTIONS_CODES


def envelope(refusal: ContentRefusal, host_id: str, status: int) -> dict[str, Any]:
    """The router's `422` body: its usual `error` (the class, `unprocessable_content`), `reason`
    (`content_refused`) and `detail`, the stage and categories (null where unsaid), and what the
    provider said — `{host, status, code, message}`."""
    return {"error": ERROR, "reason": REASON, "detail": refusal.detail(), "stage": refusal.stage,
            "categories": list(refusal.categories) if refusal.categories is not None else None,
            "provider": {"host": host_id, "status": status, "code": refusal.code, "message": refusal.message}}
