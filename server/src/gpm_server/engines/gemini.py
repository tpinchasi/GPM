"""`gemini-api`: Google's Gemini API in its own format, reached with a key (D231).

Apps speak OpenAI's format to the pool; a `gemini-api` host is sent each request translated to
Gemini's native format and its answer translated back (`translate_gemini`), as `anthropic-api` is
for Claude (S12). Gemini's OpenAI-compatible layer is not used: it cannot return a picture from
Gemini's picture models (Verified facts, 2026-12-01).

What is different about such a host:

- **It serves no path natively.** It takes OpenAI's chat, picture and embedding paths by
  translation (`translates`), and the router asks it whether what a request carries can be carried
  (`unsupported`) before choosing it.
- **The model is in the path** (`models/<id>:generateContent`), so a request's body is never
  rewritten for its build; the translation names the build in its target path.
- **The key goes in `x-goog-api-key`** (`hosted_credentials`), never as a bearer: Google's native
  endpoints document only that header.
- **Cost comes from `usageMetadata`**: prompt and cached input, and output with thinking counted in
  (D223); a picture's by its modalities (`picture_usage`).
- **Nothing is pulled, loaded or launched.** Health and the models it has come from `models`, which
  spends nothing; their ids are `models/<id>`.
- **Clips are operations of its Interactions API** (D340), run by the router's job runner,
  never on a request's path: the `video_*` members translate a job to the request that starts one
  and the provider's answers about it back (`translate_gemini_video`).
"""

from __future__ import annotations

from typing import Any, ClassVar, Optional

import httpx

from .. import hosted_video, translate_gemini, translate_gemini_video
from . import openai_api
from .base import CHAT, EMBED, IMAGE, VIDEO, Health
from .hosted import HostedOpenAIEngine

#: Models listed per page, at most (Gemini's own most).
_PAGE = 1000
#: Pages of models read at most: far beyond any provider's list, and never a loop.
_MOST_PAGES = 20


def _metadata(tail: bytes) -> Optional[dict[str, Any]]:
    """The last `usageMetadata` in an answer — a whole body, or the end of a stream, whose every
    chunk carries the running total (Google's long-output guide)."""
    for frame in openai_api._frames_from_tail(tail):
        metadata = frame.get("usageMetadata")
        if isinstance(metadata, dict):
            return metadata
    return None


class GeminiHostedEngine(HostedOpenAIEngine):
    name: ClassVar[str] = "gemini-api"
    #: Chat, embeddings, pictures and clips — what its builds serve is said per build (D142).
    kinds: ClassVar[frozenset[str]] = frozenset({CHAT, EMBED, IMAGE, VIDEO})
    #: Its picture models think before they draw, billed as output: a picture's hold covers it.
    pictures_think: ClassVar[bool] = True
    #: The size tier it draws where a request names no size (D384): its translation then sends no
    #: `imageSize`, and Gemini's own is 1K — so a build priced by size is held at that.
    picture_default_tier: ClassVar[Optional[str]] = "1K"

    # --- request path ---

    def inference_paths(self) -> set[str]:
        return set()  # every path it serves, it serves by translation

    def translates(self, path: str) -> bool:
        return path in translate_gemini.PATHS

    def unsupported(self, path: str, body: bytes) -> list[str]:
        return translate_gemini.unsupported(path, body)

    def translation(self, path: str, tag: str, *, lenient: bool, default_max_tokens: int,
                    stream: bool) -> translate_gemini.Translation:
        return translate_gemini.Translation(path, tag, lenient=lenient, default_max_tokens=default_max_tokens,
                                            stream=stream)

    def kind_of(self, path: str) -> Optional[str]:
        return openai_api.kind_of(path) if self.translates(path) else None

    def rewrite_model(self, path: str, content_type: str, body: bytes, tag: str) -> tuple[str, bytes]:
        return content_type, body  # the build is named in the path

    def with_model(self, path: str, body: bytes, tag: str) -> bytes:
        return body

    @staticmethod
    def upstream_path(path: str, elsewhere: Optional[dict[str, str]] = None) -> str:
        return path  # already the provider's, under its versioned base URL

    def is_streaming(self, path: str, body: bytes) -> bool:
        return ":streamGenerateContent" in path

    def usage(self, path: str, tail: bytes) -> tuple[Optional[int], Optional[float]]:
        metadata = _metadata(tail)
        if metadata is None:
            return None, None
        return translate_gemini.usage_of(metadata)["completion_tokens"], None

    @staticmethod
    def ask_for_usage(content_type: str, body: bytes) -> tuple[bytes, bool]:
        return body, True  # every answer says its usage

    @staticmethod
    def is_usage_frame(frame: bytes) -> bool:
        return False

    @staticmethod
    def counts(tail: bytes) -> Optional[tuple[int, int, int, int]]:
        """(input, read from cache, output, written to cache) tokens: thinking counted as output."""
        metadata = _metadata(tail)
        if metadata is None:
            return None
        said = translate_gemini.usage_of(metadata)
        prompt, completion = said["prompt_tokens"], said["completion_tokens"]
        cached = min(said["prompt_tokens_details"]["cached_tokens"], prompt)
        return prompt, cached, completion, 0

    @staticmethod
    def audio_tokens_in(tail: bytes) -> int:
        """The sound heard, in tokens (`promptTokensDetails`, modality AUDIO): billed at its own
        price, dearer than text (D232)."""
        metadata = _metadata(tail) or {}
        total = 0
        for d in metadata.get("promptTokensDetails") or []:
            count = d.get("tokenCount") if isinstance(d, dict) and d.get("modality") == "AUDIO" else None
            if isinstance(count, (int, float)) and not isinstance(count, bool) and count > 0:
                total += int(count)
        return total

    @staticmethod
    def picture_usage(tail: bytes) -> Optional[dict[str, Any]]:
        metadata = _metadata(tail)
        return translate_gemini.picture_usage(metadata) if metadata is not None else None

    # --- clips, for the job runner (D340) ---

    @staticmethod
    def video_limits() -> hosted_video.Limits:
        return translate_gemini_video.LIMITS

    @staticmethod
    def video_start(tag: str, inputs: dict[str, Any], seconds: int, size: str) -> tuple[str, dict[str, Any]]:
        return translate_gemini_video.start(tag, inputs, seconds, size)

    @staticmethod
    def video_path(name: str) -> Optional[str]:
        return translate_gemini_video.operation_path(name)

    @staticmethod
    def video_cancel_path(name: str) -> Optional[str]:
        return translate_gemini_video.cancel_path(name)

    @staticmethod
    def video_read(answer: Any) -> hosted_video.Operation:
        return translate_gemini_video.read(answer)

    def video_refusal(self, status: int, body: bytes) -> str:
        return translate_gemini_video.refusal(status, body, self.refusal(status, body))

    @staticmethod
    def video_failure(errors: tuple[tuple[str, str], ...]) -> str:
        return translate_gemini_video.failure(errors)

    # --- probe path: nothing here spends ---

    async def health(self, client: httpx.AsyncClient) -> Health:
        try:
            response = await client.get("models", params={"pageSize": 1})
        except httpx.HTTPError as exc:
            return Health(ok=False, detail=str(exc) or type(exc).__name__)
        if response.status_code in (400, 401, 403):
            return Health(ok=False, detail=f"the provider refused the key ({response.status_code})")
        if response.status_code != 200:
            return Health(ok=False, detail=f"models returned {response.status_code}")
        return Health(ok=True)

    async def listing(self, client: httpx.AsyncClient) -> list:
        """Gemini's models, every page, each with its `name` as its `id` — `models/<id>`."""
        entries: list = []
        token: Optional[str] = None
        for _ in range(_MOST_PAGES):
            params: dict[str, Any] = {"pageSize": _PAGE}
            if token:
                params["pageToken"] = token
            response = await client.get("models", params=params)
            response.raise_for_status()
            body = response.json()
            for model in body.get("models") or [] if isinstance(body, dict) else []:
                if isinstance(model, dict) and isinstance(model.get("name"), str):
                    entries.append({**model, "id": model["name"]})
            token = body.get("nextPageToken") if isinstance(body, dict) else None
            if not token:
                break
        return entries
