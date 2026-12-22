"""What pictures, speech and a live voice session cost (S21): the most a request may cost, held
before it is sent, and what its answer did cost, charged after (D165, D166).

Chat is priced by tokens and its worst case is the prompt and `max_tokens`. These kinds are priced
otherwise, and each has its own worst case:

- **A picture** is held at `n` times the build's `per_image` — the price of its dearest size and
  quality — or, where the build prices its sizes apart (`per_image_by_size`, D384) and the request's
  `size` falls in a tier it lists, that tier's figure; plus its prompt, any pictures sent in, and the
  partial pictures a stream asks for. Its answer is charged by the cost the provider states where it
  states one, else by its token counts at the image token prices, else by the pictures it holds at
  the figure it was held at.
- **Speech** says no usage in its answer, so it is charged what it is held at: the characters sent
  at the per-character price — exact — and, for a voice priced by the second, the longest ordinary
  text could take at the speed asked: an over-charge by design for ordinary text. Text that says
  more than it spells — long numbers, abbreviations — can take longer, and is then charged less
  than its length (an unverified bound, D225).
- **A live session** is charged from each answer's usage as it comes, and holds at every moment at
  least what one more answer could cost (`most_per_answer`).

Everything here is on the router's request path: arithmetic and parsing, no I/O.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

#: The slowest speech is spoken, in characters a second at `speed` 1 — about half the rate of
#: ordinary speech, so a voice priced by the second is never held or charged under its length.
SLOWEST_CHARACTERS_PER_S = 8.0
#: The most tokens one picture sent in to be edited may count as, at the image input price: more
#: than any provider documents for its largest input at its highest fidelity.
MOST_TOKENS_PER_PICTURE_IN = 10_000
#: What each partial picture a streamed picture asks for adds, in output image tokens (OpenAI's
#: image generation guide).
TOKENS_PER_PARTIAL_PICTURE = 100
#: The most image tokens one picture made counts as where its build is priced by them: Gemini's
#: largest, a 4K picture from gemini-3.1-flash-image (its pricing page, 2026-12-01) — so a price
#: per picture given for a smaller size never holds a larger one short (D231).
MOST_TOKENS_PER_PICTURE_OUT = 2520
#: The thinking one picture may take, held at the price its thinking is charged at: Gemini's picture
#: models think before they draw (unverified bound, D231).
THINKING_PER_PICTURE = 4096
#: The most tokens a picture sent in a chat request may count as, at least: a picture of a hundred
#: bytes is still a tile or more to the provider (258 to 1 120 tokens at Gemini, up to 1 105 at
#: OpenAI's high detail), which a hold counting bytes would miss.
TOKENS_PER_PICTURE_SENT = 3000
#: One dollar in xAI's ticks, where an answer states its cost in them.
_TICKS_PER_DOLLAR = 1e10


#: A picture's size tiers, by its longest side in pixels (D384): up to 1024 is `1K`, up to 2048
#: `2K`, longer `4K` — Gemini's `imageSize` words, which its translation sends by this same rule.
SIZE_TIERS = ("1K", "2K", "4K")
#: The most image tokens one picture of each tier counts as where its build is priced by them: the
#: largest Google lists for its picture models at that size (1 120 at 1K, 1 680 at 2K) and Gemini's
#: largest at 4K — so a tier's figure set too low never holds a picture under what its tokens are
#: charged at (D384).
TOKENS_BY_TIER = {"1K": 1120, "2K": 1680, "4K": 2520}


def size_tier(width: int, height: int) -> str:
    """The tier of a picture this many pixels wide and high, by its longest side."""
    longest = max(width, height)
    return "1K" if longest <= 1024 else "2K" if longest <= 2048 else "4K"


def picture_size_tier(size: Any) -> Optional[str]:
    """The tier a request's `size` (`WIDTHxHEIGHT`) asks for; None for `auto`, anything absent, or
    anything not two positive whole numbers — which is held at the dearest."""
    if not isinstance(size, str):
        return None
    width, sep, height = size.strip().lower().partition("x")
    if not sep or not width.isdigit() or not height.isdigit():
        return None
    w, h = int(width), int(height)
    return size_tier(w, h) if w > 0 and h > 0 else None


def per_picture(price: Any, tier: Optional[str]) -> Optional[float]:
    """The figure one picture of this tier is priced at, where the build lists its tiers and this
    one among them (D384); None otherwise — the dearest then."""
    by_size = getattr(price, "per_image_by_size", None)
    if not by_size or tier is None:
        return None
    return by_size.get(tier)


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return None
    return float(value)


def _per_million(count: Any, price: Optional[float]) -> float:
    number = _number(count)
    return (number or 0.0) * (price or 0.0) / 1e6


# --- the worst case ---


def most_for_pictures(price: Any, pictures: int, prompt_characters: int, pictures_in: int = 0,
                      partials: int = 0, thinks: bool = False, tier: Optional[str] = None) -> float:
    """The most a picture request may cost: each picture at the dearest — or at its size's figure,
    where the build lists one for the `tier` asked (D384) — its prompt counted a token a character,
    each picture sent in at the most it could count as, and the partial pictures of a stream."""
    if price.plan:
        return 0.0
    sized = per_picture(price, tier)
    if sized is not None and tier is not None:
        # The tier's figure, never under what the tier's most tokens are charged at (D384).
        one = max(sized, _per_million(TOKENS_BY_TIER[tier], price.image_output))
    else:
        one = max(price.per_image or 0.0, _per_million(MOST_TOKENS_PER_PICTURE_OUT, price.image_output))
    made = pictures * one
    if thinks:
        # Thinking, held at what it is charged at (`picture_cost`): the text price, else the image's.
        made += pictures * _per_million(THINKING_PER_PICTURE, price.output or price.image_output)
    made += pictures * partials * _per_million(TOKENS_PER_PARTIAL_PICTURE, price.image_output)
    prompt = _per_million(prompt_characters, max(price.input or 0.0, price.image_input or 0.0))
    one_in = max(price.per_image_in or 0.0, _per_million(MOST_TOKENS_PER_PICTURE_IN, price.image_input or price.input))
    return made + prompt + pictures_in * one_in


def longest_speech_s(characters: int, speed: float) -> float:
    return characters / (SLOWEST_CHARACTERS_PER_S * max(speed, 0.25))


def speech_cost(price: Any, characters: int, speed: float) -> float:
    """What speaking this text costs — held and charged alike, since the answer says nothing of
    its own: per character where the build is priced so, per second at the longest it could take
    where it is priced so, and the dearer of the two where it names both."""
    if price.plan:
        return 0.0
    by_characters = _per_million(characters, price.per_million_characters)
    by_seconds = longest_speech_s(characters, speed) * (price.per_second or 0.0)
    return max(by_characters, by_seconds)


def most_per_answer(price: Any, context_tokens: int, most_out: int) -> float:
    """The most one answer of a live session may cost: its whole context heard as audio at the
    dearest input price, and all it may say at the dearest output price."""
    if price.plan:
        return 0.0
    heard = max(price.input or 0.0, price.audio_input or 0.0, price.image_input or 0.0)
    said = max(price.output or 0.0, price.audio_output or 0.0)
    return _per_million(context_tokens, heard) + _per_million(most_out, said)


# --- reading an answer ---

_USAGE = re.compile(r'"usage"\s*:\s*\{')


def last_usage(data: bytes) -> Optional[dict[str, Any]]:
    """The last `usage` object in an answer — a whole body or the tail of a stream — found in its
    text, since a picture's base64 makes the frame around it too long to keep whole. Decoded once;
    a large answer is read in a worker thread by the router."""
    text = data.decode("utf-8", "replace")
    decoder = json.JSONDecoder()
    for match in reversed(list(_USAGE.finditer(text))):
        try:
            value, _ = decoder.raw_decode(text, match.end() - 1)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def stated_cost(usage: Optional[dict[str, Any]]) -> Optional[float]:
    """The dollars a provider says an answer cost, where it says (OpenRouter's `usage.cost`; xAI's
    `cost_in_usd_ticks`): the provider's own figure is charged over any the pool computes."""
    if not isinstance(usage, dict):
        return None
    cost = _number(usage.get("cost"))
    if cost is not None:
        return cost
    ticks = _number(usage.get("cost_in_usd_ticks"))
    return ticks / _TICKS_PER_DOLLAR if ticks is not None else None


def pictures_in_answer(body: bytes) -> Optional[int]:
    """How many pictures a whole answer holds, or None where it is not one JSON object."""
    try:
        answer = json.loads(body)
    except ValueError:
        return None
    data = answer.get("data") if isinstance(answer, dict) else None
    if not isinstance(data, list):
        return None
    return sum(1 for item in data if isinstance(item, dict) and ("b64_json" in item or "url" in item))


def refused_picture_cost(price: Any, usage: Optional[dict[str, Any]]) -> float:
    """What a picture answer refused for its content cost (D383): no picture was made, so only its
    counts, as its engine read them — input at the input price, output (thinking) at the output
    price, each falling back on the image's — or nothing where it says none. Never a picture's price."""
    if price.plan or not isinstance(usage, dict):
        return 0.0
    stated = stated_cost(usage)
    if stated is not None:
        return stated
    return (_per_million(usage.get("input_tokens"), price.input or price.image_input)
            + _per_million(usage.get("output_tokens"), price.output or price.image_output))


def picture_cost(price: Any, answer: bytes, pictures_in: int = 0,
                 usage: Optional[dict[str, Any]] = None, tier: Optional[str] = None) -> Optional[float]:
    """What a picture answer cost: the provider's own figure; else its token counts at the image
    token prices; else its pictures at `per_image` — or at its size's figure, where the build lists
    one for the `tier` asked (D384). None where the answer says none of these — the hold is then
    charged. `usage`, where given, is the answer's counts as its engine read them from its
    provider's own format (OpenAI's image usage shape, D231)."""
    if price.plan:
        return 0.0
    if usage is None:
        usage = last_usage(answer)
    stated = stated_cost(usage)
    if stated is not None:
        return stated
    if isinstance(usage, dict) and price.image_output is not None and _number(usage.get("output_tokens")) is not None:
        details_in = usage.get("input_tokens_details") if isinstance(usage.get("input_tokens_details"), dict) else {}
        details_out = usage.get("output_tokens_details") if isinstance(usage.get("output_tokens_details"), dict) else {}
        total_in = _number(usage.get("input_tokens")) or 0.0
        image_in = _number(details_in.get("image_tokens")) or 0.0
        text_in = _number(details_in.get("text_tokens"))
        text_in = text_in if text_in is not None else max(0.0, total_in - image_in)
        total_out = _number(usage.get("output_tokens")) or 0.0
        text_out = _number(details_out.get("text_tokens")) or 0.0
        image_out = _number(details_out.get("image_tokens"))
        image_out = image_out if image_out is not None else max(0.0, total_out - text_out)
        return (_per_million(text_in, price.input or price.image_input)
                + _per_million(image_in, price.image_input or price.input)
                + _per_million(image_out, price.image_output)
                + _per_million(text_out, price.output or price.image_output))
    made = pictures_in_answer(answer)
    one = per_picture(price, tier)
    one = one if one is not None else price.per_image
    if made is None or one is None:
        return None
    return made * one + pictures_in * (price.per_image_in or 0.0)


def answer_cost(price: Any, usage: dict[str, Any]) -> float:
    """What one answer of a live session cost, from its `usage` (OpenAI's Realtime API): text,
    audio and pictures heard — fresh or from the provider's cache — and text and audio said."""
    if price.plan:
        return 0.0
    stated = stated_cost(usage)
    if stated is not None:
        return stated
    heard = usage.get("input_token_details") if isinstance(usage.get("input_token_details"), dict) else {}
    cached = heard.get("cached_tokens_details") if isinstance(heard.get("cached_tokens_details"), dict) else {}
    said = usage.get("output_token_details") if isinstance(usage.get("output_token_details"), dict) else {}

    def fresh(kind: str) -> float:
        return max(0.0, (_number(heard.get(kind)) or 0.0) - (_number(cached.get(kind)) or 0.0))

    if not heard:
        # No breakdown: all of it at the dearest input price, and all said at the dearest output.
        return (_per_million(usage.get("input_tokens"), max(price.input or 0.0, price.audio_input or 0.0,
                                                            price.image_input or 0.0))
                + _per_million(usage.get("output_tokens"), max(price.output or 0.0, price.audio_output or 0.0)))
    text_in, audio_in, image_in = fresh("text_tokens"), fresh("audio_tokens"), fresh("image_tokens")
    cost = (_per_million(text_in, price.input) + _per_million(audio_in, price.audio_input)
            + _per_million(image_in, price.image_input or price.input)
            + _per_million(cached.get("text_tokens"), price.cached_input if price.cached_input is not None else price.input)
            + _per_million(cached.get("audio_tokens"),
                           price.cached_audio_input if price.cached_audio_input is not None else price.audio_input)
            + _per_million(cached.get("image_tokens"), price.cached_input if price.cached_input is not None
                           else (price.image_input or price.input)))
    if said:
        cost += _per_million(said.get("text_tokens"), price.output) + _per_million(said.get("audio_tokens"), price.audio_output)
    else:
        cost += _per_million(usage.get("output_tokens"), max(price.output or 0.0, price.audio_output or 0.0))
    return cost
