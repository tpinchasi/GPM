"""The OpenAI-shaped HTTP surface, shared by every engine that speaks it (D89).

Two engines in this pool serve these paths: vLLM speaks them natively, and Ollama serves them
beside its own. The request-path rules — which paths take a worker, where the model name is,
when a response streams, how to read the token counts back — are properties of *the protocol*,
not of either engine, so they live here and both adapters use them.

Everything in this module is on the router's request path: cheap, synchronous, no I/O.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Optional

from . import multipart
from .base import (
    CHAT,
    CUTOUT,
    EMBED,
    ENHANCE,
    GUIDANCE,
    IMAGE,
    RERANK,
    SOUND,
    SPEECH,
    TRANSCRIBE,
    AmbiguousField,
    InvalidField,
    MediaNotInline,
    RequestFacts,
)

#: Paths that take a worker. `/v1/models` is excluded on purpose: listing models is metadata,
#: costs an engine nothing, and must not consume capacity the pool is counting.
INFERENCE_PATHS = frozenset({
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/responses",
})

#: Of those, the ones that can stream. Embeddings answer in one piece.
STREAMING_PATHS = frozenset({"/v1/chat/completions", "/v1/completions", "/v1/responses"})

#: Paths only some engines serve (D142). Never part of `INFERENCE_PATHS`, which every engine
#: speaking this protocol inherits: an engine claims these itself, or it does not serve them.
TRANSCRIBE_PATHS = frozenset({"/v1/audio/transcriptions", "/v1/audio/translations"})
RERANK_PATHS = frozenset({"/v1/rerank"})
#: Pictures made or edited, and text spoken (S21): served by hosted APIs, which claim them.
GENERATE_PATH, EDIT_PATH = "/v1/images/generations", "/v1/images/edits"
IMAGE_PATHS = frozenset({GENERATE_PATH, EDIT_PATH})
SPEECH_PATH = "/v1/audio/speech"
SPEECH_PATHS = frozenset({SPEECH_PATH})
#: Sound that is not speech, made from words (S29, D346): the pool's own path — OpenAI has
#: none — named as pictures' is, beside OpenAI's other audio paths.
SOUND_PATH = "/v1/audio/generations"
SOUND_PATHS = frozenset({SOUND_PATH})
#: A recording made better (S29 (c), D358): the pool's own path, a form as transcription's.
ENHANCE_PATH = "/v1/audio/enhancements"
ENHANCE_PATHS = frozenset({ENHANCE_PATH})
#: A picture's foreground cut out (D3XX): the pool's own path, a form beside OpenAI's picture paths.
CUTOUT_PATH = "/v1/images/cutout"
CUTOUT_PATHS = frozenset({CUTOUT_PATH})

_KIND_BY_PATH = {
    **{path: CHAT for path in STREAMING_PATHS},
    "/v1/embeddings": EMBED,
    **{path: TRANSCRIBE for path in TRANSCRIBE_PATHS},
    **{path: RERANK for path in RERANK_PATHS},
    **{path: IMAGE for path in IMAGE_PATHS},
    **{path: SPEECH for path in SPEECH_PATHS},
    **{path: SOUND for path in SOUND_PATHS},
    **{path: ENHANCE for path in ENHANCE_PATHS},
    **{path: CUTOUT for path in CUTOUT_PATHS},
}


def kind_of(path: str) -> Optional[str]:
    return _KIND_BY_PATH.get(path)


#: The fields the pool itself reads from a JSON body. Each may appear once at the top level,
#: spelled exactly. An engine whose decoder matches keys ignoring case — Go's, so Ollama's —
#: reads `"MODEL"` where the pool reads `"model"`, and with both present the pool would check
#: one value and the engine serve another (D141).
POOL_FIELDS = frozenset({"model", "stream", "response_format", "format"})
#: The fields the pool reads to learn what a request carries (D143), held to the same rule: an
#: engine reading `"Messages"` would see a picture the pool did not, and the pool would have sent
#: it to a build that does not take one.
INPUT_FIELDS = frozenset({"messages", "input", "query", "documents"})
#: Inside each message, the fields that carry pictures: its content parts, and Ollama's `images`.
MESSAGE_FIELDS = frozenset({"content", "images"})

_WHITESPACE = re.compile(r"[ \t\n\r]*")
_DECODER = json.JSONDecoder()


class _Written(dict):
    """A JSON object as decoded, remembering its keys as they were written — repeats and letter
    case included — so a field the pool reads inside it can be held to D141's rule."""

    __slots__ = ("written",)


def _keep_written(pairs: list[tuple[str, Any]]) -> _Written:
    found = _Written(pairs)
    found.written = tuple(key for key, _ in pairs)
    return found


_KEEPING_DECODER = json.JSONDecoder(object_pairs_hook=_keep_written)


def members(body: bytes, keep_written: bool = False) -> Optional[list[tuple[str, Any, int, int]]]:
    """The top-level object's members in order, duplicates included: each key, its value, and
    where the value starts and ends in the decoded text. None when the body is not one JSON
    object in UTF-8 — including nesting too deep to parse, which is a refusal, not a crash.
    With `keep_written`, every nested object remembers its keys as written (`written_once`)."""
    decoder = _KEEPING_DECODER if keep_written else _DECODER
    try:
        text = body.decode("utf-8")
        at = _WHITESPACE.match(text).end()
        if text[at:at + 1] != "{":
            return None
        at = _WHITESPACE.match(text, at + 1).end()
        found: list[tuple[str, Any, int, int]] = []
        if text[at:at + 1] == "}":
            at += 1
        else:
            while True:
                if text[at:at + 1] != '"':
                    return None
                key, at = _DECODER.raw_decode(text, at)
                at = _WHITESPACE.match(text, at).end()
                if text[at:at + 1] != ":":
                    return None
                start = _WHITESPACE.match(text, at + 1).end()
                value, at = decoder.raw_decode(text, start)
                found.append((key, value, start, at))
                at = _WHITESPACE.match(text, at).end()
                if text[at:at + 1] == ",":
                    at = _WHITESPACE.match(text, at + 1).end()
                    continue
                if text[at:at + 1] != "}":
                    return None
                at += 1
                break
        if _WHITESPACE.match(text, at).end() != len(text):
            return None
        return found
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None


def decode(body: bytes) -> dict[str, Any]:
    found = members(body)
    return {key: value for key, value, _, _ in found} if found is not None else {}


def requested_model(body: bytes) -> Optional[str]:
    """The top-level `model`, after refusing a body in which a field the pool reads is named
    twice or in another letter case (`AmbiguousField`)."""
    found = members(body)
    return None if found is None else model_of(found)


def model_of(found: list[tuple[str, Any, int, int]], fields: frozenset[str] = POOL_FIELDS) -> Optional[str]:
    """The top-level `model`, after holding each of `fields` to D141's rule."""
    _once((key for key, _, _, _ in found), fields)
    model = next((value for key, value, _, _ in found if key == "model"), None)
    return model if isinstance(model, str) else None


def _once(keys: Iterable[str], fields: frozenset[str]) -> None:
    """Each of `fields` at most once among these keys, spelled exactly; `AmbiguousField` if not."""
    seen: set[str] = set()
    for key in keys:
        folded = key.casefold()
        if folded in fields:
            if key != folded or folded in seen:
                raise AmbiguousField(folded)
            seen.add(folded)


def written_once(found: Any, fields: frozenset[str]) -> None:
    """D141's rule inside one nested object the pool reads — a message, a ranked document — and
    never at every depth: a JSON schema's properties may differ only in case, and the pool reads
    none of them. Needs the object decoded by `members(..., keep_written=True)`."""
    _once(getattr(found, "written", ()), fields)


def with_model(body: bytes, tag: str) -> bytes:
    """The body with the top-level `model` value replaced — the one `requested_model` read —
    and every other byte untouched. Re-serialising would reorder keys and renormalise numbers
    and whitespace, the passthrough drift the contract forbids; a pattern over the raw bytes
    would rewrite whichever `"model"` came first, nested or not."""
    found = members(body)
    for key, _, start, end in found or ():
        if key == "model":
            text = body.decode("utf-8")
            return (text[:start] + json.dumps(tag) + text[end:]).encode("utf-8")
    return body


# --- reading a request once (D144): kind, inputs and the fields the pool routes on ---

#: The parts a message may carry, and what each is (D143). A closed table: a part the pool does
#: not know might be a link an engine fetches, so it is refused rather than passed on.
_TEXT_PARTS = frozenset({"text", "input_text", "output_text", "refusal"})
_IMAGE_PARTS = frozenset({"image_url", "input_image"})
_AUDIO_PARTS = frozenset({"input_audio"})
#: A clip a chat asks about, read as video (D334): sent only to a build said to read one.
_VIDEO_PARTS = frozenset({"video_url"})


def inputs_of_content(content: Any) -> set[str]:
    """What one message's content carries besides text. A string is text; anything that is not a
    list of parts is the engine's to judge, as it always was."""
    if not isinstance(content, list):
        return set()
    found: set[str] = set()
    for part in content:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in _TEXT_PARTS:
            continue
        if kind in _IMAGE_PARTS:
            url = part.get("image_url")
            if isinstance(url, dict):
                url = url.get("url")
            if not (isinstance(url, str) and url.startswith("data:")):
                raise MediaNotInline("a picture given by link rather than inside the request")
            found.add("image")
        elif kind in _AUDIO_PARTS:
            audio = part.get("input_audio")
            if not (isinstance(audio, dict) and isinstance(audio.get("data"), str) and "url" not in audio):
                raise MediaNotInline("a sound given by link rather than inside the request")
            found.add("audio")
        elif kind in _VIDEO_PARTS:
            url = part.get("video_url")
            if isinstance(url, dict):
                url = url.get("url")
            if not (isinstance(url, str) and url.startswith("data:")):
                raise MediaNotInline("a clip given by link rather than inside the request")
            found.add("video")
        else:
            raise MediaNotInline("a part of a type the pool does not accept")
    return found


def _is_message(item: dict[str, Any]) -> bool:
    """A message among the other items a responses request's `input` may hold. Its role is found
    in any letter case, as an engine reading keys that way would find it."""
    return item.get("type") == "message" or any(
        key.casefold() == "role" for key in getattr(item, "written", item)
    )


def _message_inputs(message: dict[str, Any]) -> set[str]:
    written_once(message, MESSAGE_FIELDS)
    return inputs_of_content(message.get("content"))


def _messages_inputs(messages: Any) -> set[str]:
    """A chat request's `messages`: every one a message, whatever its role is spelled."""
    found: set[str] = set()
    for message in messages if isinstance(messages, list) else ():
        if isinstance(message, dict):
            found |= _message_inputs(message)
    return found


def inputs_of_request(fields: dict[str, Any]) -> frozenset[str]:
    """Pictures and sound anywhere in a chat-shaped request: `messages` (chat) or `input`
    (responses), each message's content parts. A responses request's other items — a function's
    output, a model's own reasoning — carry nothing an engine would fetch, and are left alone."""
    found = _messages_inputs(fields.get("messages"))
    items = fields.get("input")
    for item in items if isinstance(items, list) else ():
        if isinstance(item, dict) and _is_message(item):
            found |= _message_inputs(item)
    return frozenset(found)


def _item_inputs(item: Any) -> set[str]:
    """What one thing to embed or rank carries (D143): text or tokens; a message; an object of
    content parts (`{"content": [...]}`); a list of parts; or one part on its own. vLLM takes
    pictures in all of these and fetches a link itself (D146), so every one goes through the
    same closed table, inline only."""
    if isinstance(item, list):
        return inputs_of_content(item)
    if not isinstance(item, dict):
        return set()
    if _is_message(item):
        return _message_inputs(item)
    if any(key.casefold() == "content" for key in getattr(item, "written", item)):
        written_once(item, frozenset({"content"}))
        return inputs_of_content(item.get("content"))
    return inputs_of_content([item])


def inputs_of_embedding(fields: dict[str, Any]) -> frozenset[str]:
    """Pictures and sound in an embedding request: chat-shaped `messages`, or `input` — one item
    or a list of them."""
    found = _messages_inputs(fields.get("messages"))
    items = fields.get("input")
    for item in items if isinstance(items, list) else [items]:
        found |= _item_inputs(item)
    return frozenset(found)


def inputs_of_ranking(fields: dict[str, Any]) -> frozenset[str]:
    """Pictures and sound in a ranking request: its `query`, and each of its `documents` — or
    the one object of content parts that stands for them all."""
    found = _item_inputs(fields.get("query"))
    documents = fields.get("documents")
    for document in documents if isinstance(documents, list) else [documents]:
        found |= _item_inputs(document)
    return frozenset(found)


#: Where each kind of JSON request carries its pictures and sound.
_INPUTS_OF = {CHAT: inputs_of_request, EMBED: inputs_of_embedding, RERANK: inputs_of_ranking}


def json_facts(path: str, body: bytes) -> RequestFacts:
    """The facts of a JSON request on this protocol's paths, from one parse."""
    kind = kind_of(path) or CHAT
    found = members(body, keep_written=True)
    if found is None:
        return RequestFacts(model=None, kind=kind)
    model = model_of(found, POOL_FIELDS | INPUT_FIELDS)
    fields = {key: value for key, value, _, _ in found}
    response_format = fields.get("response_format")
    reader = _INPUTS_OF.get(kind)
    return RequestFacts(
        model=model,
        kind=kind,
        inputs=reader(fields) if reader is not None else frozenset(),
        stream=path in STREAMING_PATHS and bool(fields.get("stream", False)),
        wants_schema=isinstance(response_format, dict) and response_format.get("type") == "json_schema",
        pictures_in=pictures_sent_in(fields) if kind == CHAT else 0,
    )


def pictures_sent_in(fields: dict[str, Any]) -> int:
    """How many pictures a chat request's messages carry: what its hold counts each of at a floor
    (D231), since a provider bills a picture by its tiles, not its bytes."""
    count = 0
    for container in (fields.get("messages"), fields.get("input")):
        for message in container if isinstance(container, list) else ():
            content = message.get("content") if isinstance(message, dict) else None
            for part in content if isinstance(content, list) else ():
                if isinstance(part, dict) and part.get("type") in _IMAGE_PARTS:
                    count += 1
    return count


# --- pictures and speech (S21): what their worst case is held from ---

#: The fields the pool reads from a picture request, each once and in lower case (D141): every
#: one of them sets what the request may cost, or what it carries — `negative_prompt` that it asks
#: for guidance (D326).
IMAGE_FIELDS = frozenset({"model", "prompt", "stream", "n", "size", "quality", "partial_images", "images", "mask",
                          "response_format", "negative_prompt"})
#: The fields the pool reads from a speech request — and those a speech build's translation
#: carries (D269): the voice, above all, is read once, so no two readers hear different ones. And
#: `read_as` (D280), the pool's own: whether the answer is the speech or how its text is read.
SPEECH_FIELDS = frozenset({"model", "input", "speed", "stream_format", "voice", "response_format", "seed",
                           "read_as"})
#: The fields the pool reads from a sound request (D346): each once and in lower case, as
#: each sets what is made — and what a sound build's translation carries.
SOUND_FIELDS = frozenset({"model", "prompt", "seconds", "response_format", "seed", "n", "negative_prompt", "steps",
                          "guidance", "stream"})
#: A sound request's bounds (D346): its words, its shortest length (its longest is the
#: pool's `sounds.max_seconds`, held by the router), its formats, its seed, steps and guidance — the
#: same as the `pytorch` engine's sound task holds them.
SOUND_MOST_CHARACTERS = 2000
SOUND_LEAST_SECONDS = 0.5
SOUND_FORMATS = ("wav", "flac", "mp3", "opus")
SOUND_MOST_SEED = 2**31 - 1
SOUND_MOST_STEPS = 100
SOUND_MOST_GUIDANCE = 50
#: The most pictures one request may ask for: OpenAI's limit, and the most any provider documents.
MOST_PICTURES = 10
#: The pictures an edit may carry: OpenAI's limit of 16, and its mask.
MOST_PICTURES_IN = 16
#: The partial pictures a streamed picture may ask for (OpenAI's 0 to 3).
MOST_PARTIALS = 3
#: How slowly speech may be asked for, and how fast: OpenAI's range for `speed`.
SLOWEST_SPEED, FASTEST_SPEED = 0.25, 4.0
#: The file fields of an edit sent as a form: its pictures (a list, `image[]`, or one, `image`)
#: and its mask.
_EDIT_FILES = frozenset({"image[]", "image"})


def _whole_number(value: Any, name: str, least: int, most: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not least <= value <= most:
        raise InvalidField(name, f"a whole number from {least} to {most}")
    return value


#: Top-level fields of a picture request that are the request's own text, never a picture.
_PICTURE_TEXT_FIELDS = frozenset({"model", "prompt", "user", "negative_prompt"})


def _pictures_sent(value: Any, where: str) -> int:
    """How many pictures a field of a picture request sends inside it (`data:` URLs), anywhere in
    it — and `MediaNotInline` for a link or a `file_id` anywhere: a provider's own field for a
    picture (`image`, `image_url`, `input_references`, ...) is held to the inline rule as `images`
    is, and counted for the hold. A link would make the provider fetch from wherever the app points
    it, and a `file_id` names a file in the provider's account, out of an app's reach (S21). Read
    without recursion, so no depth of nesting is a crash."""
    count = 0
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            text = item.strip().lower()
            if text.startswith(("http://", "https://", "ftp://", "//")):
                raise MediaNotInline(f"{where} gives a picture by link rather than inside the request")
            count += text.startswith("data:")
        elif isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, dict):
            if any(key.casefold() == "file_id" for key in item):
                raise MediaNotInline(f"{where} names a picture by file id rather than sending it")
            stack.extend(item.values())
    return count


def image_facts(path: str, body: bytes) -> RequestFacts:
    """A picture request sent as JSON: how many pictures it asks for, and how many it sends."""
    found = members(body, keep_written=True)
    if found is None:
        return RequestFacts(model=None, kind=IMAGE)
    model = model_of(found, IMAGE_FIELDS)
    fields = {key: value for key, value, _, _ in found}
    pictures = _whole_number(fields.get("n", 1), "n", 1, MOST_PICTURES) if fields.get("n") is not None else 1
    sent = fields.get("images")
    if path == EDIT_PATH and sent is not None and (not isinstance(sent, list) or not 1 <= len(sent) <= MOST_PICTURES_IN):
        raise InvalidField("images", f"a list of 1 to {MOST_PICTURES_IN} pictures")
    # The request's own text is exempt only where it is text: a prompt that is an object is read.
    pictures_in = sum(_pictures_sent(value, f"`{key}`") for key, value in fields.items()
                      if not (key in _PICTURE_TEXT_FIELDS and isinstance(value, str)))
    partials = fields.get("partial_images")
    partials = _whole_number(partials, "partial_images", 0, MOST_PARTIALS) if partials is not None else 0
    prompt = fields.get("prompt")
    # A negative prompt asks for guidance, which a build distilled to draw without it refuses
    # (D326). Only it, on this path: a build here is never sent a `guidance` (D228).
    guided = isinstance(fields.get("negative_prompt"), str)
    return RequestFacts(
        model=model, kind=IMAGE,
        inputs=frozenset(({"image"} if pictures_in else set()) | ({GUIDANCE} if guided else set())),
        stream=fields.get("stream") is True, pictures=pictures, pictures_in=pictures_in, partials=partials,
        characters=len(prompt) if isinstance(prompt, str) else 0,
        size=fields.get("size") if isinstance(fields.get("size"), str) else None,
    )


def edit_upload_facts(content_type: str, body: bytes) -> RequestFacts:
    """A picture edit sent as a form: its files are its pictures, read as an upload is (D144)."""
    parts = multipart.parse(content_type, body, max_parts=MOST_PICTURES_IN + 24, repeatable=frozenset({"image[]"}))
    n = multipart.field(parts, "n")
    try:
        pictures = _whole_number(int(n.strip()), "n", 1, MOST_PICTURES) if n is not None else 1
    except ValueError:
        raise InvalidField("n", f"a whole number from 1 to {MOST_PICTURES}") from None
    pictures_in = sum(1 for part in parts if part.filename is not None and part.name in _EDIT_FILES | {"mask"})
    for part in parts:
        # A text field is held to the inline rule as JSON is: a picture by link or `file_id` in any
        # field but the request's own text is refused, and one sent as a `data:` URL counted.
        if part.filename is None and part.name.casefold() not in _PICTURE_TEXT_FIELDS:
            if part.name.casefold() == "file_id":
                raise MediaNotInline(f"`{part.name}` names a picture by file id rather than sending it")
            try:
                value = part.data.decode("utf-8")
            except UnicodeDecodeError:
                continue
            pictures_in += _pictures_sent(value, f"`{part.name}`")
    if sum(1 for part in parts if part.filename is not None and part.name in _EDIT_FILES) > MOST_PICTURES_IN:
        raise InvalidField("image[]", f"1 to {MOST_PICTURES_IN} pictures")
    for name in ("size", "quality", "stream", "prompt"):
        multipart.field(parts, name)  # each a plain text field, once (D141), where it is sent
    stream = (multipart.field(parts, "stream") or "").strip().lower() == "true"
    partials = multipart.field(parts, "partial_images")
    try:
        partials = _whole_number(int(partials.strip()), "partial_images", 0, MOST_PARTIALS) if partials is not None else 0
    except ValueError:
        raise InvalidField("partial_images", f"a whole number from 0 to {MOST_PARTIALS}") from None
    prompt = multipart.field(parts, "prompt") or ""
    return RequestFacts(model=multipart.field(parts, "model"), kind=IMAGE,
                        inputs=frozenset({"image"}) if pictures_in else frozenset(), stream=stream,
                        pictures=pictures, pictures_in=pictures_in, partials=partials, characters=len(prompt),
                        size=multipart.field(parts, "size"))


def speech_facts(body: bytes) -> RequestFacts:
    """Text to speak: its length, and how fast it is to be spoken."""
    found = members(body, keep_written=True)
    if found is None:
        return RequestFacts(model=None, kind=SPEECH)
    model = model_of(found, SPEECH_FIELDS)
    fields = {key: value for key, value, _, _ in found}
    text = fields.get("input")
    if not isinstance(text, str):
        raise InvalidField("input", "the text to speak")
    speed = fields.get("speed", 1.0)
    if speed is None:
        speed = 1.0
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not SLOWEST_SPEED <= speed <= FASTEST_SPEED:
        raise InvalidField("speed", f"a number from {SLOWEST_SPEED} to {FASTEST_SPEED}")
    read_as = fields.get("read_as", False)
    if not isinstance(read_as, bool):
        raise InvalidField("read_as", "true or false")
    return RequestFacts(model=model, kind=SPEECH, stream=fields.get("stream_format") == "sse",
                        characters=len(text), speed=float(speed), read_as=read_as)


def _a_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and value == value \
        and value not in (float("inf"), float("-inf"))


def sound_facts(body: bytes) -> RequestFacts:
    """A sound from words (D346): its words, its length and how it is to be made, each held
    to its bounds and refused by name — `InvalidField` — before any host is chosen. One sound a
    request: `n` other than 1 is refused, as a picture build's is (D228). Its longest length is the
    pool's (`sounds.max_seconds`), held by the router."""
    found = members(body, keep_written=True)
    if found is None:
        return RequestFacts(model=None, kind=SOUND)
    model = model_of(found, SOUND_FIELDS)
    fields = {key: value for key, value, _, _ in found}
    prompt = fields.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > SOUND_MOST_CHARACTERS:
        raise InvalidField("prompt", f"what to hear, in words: 1 to {SOUND_MOST_CHARACTERS} characters")
    seconds = fields.get("seconds")
    if seconds is not None and (not _a_number(seconds) or seconds < SOUND_LEAST_SECONDS):
        raise InvalidField("seconds", f"the sound's length: a number of seconds from {SOUND_LEAST_SECONDS:g}")
    kind = fields.get("response_format")
    if kind is not None and kind not in SOUND_FORMATS:
        raise InvalidField("response_format", f"one of {', '.join(SOUND_FORMATS)}")
    n = fields.get("n")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n != 1):
        raise InvalidField("n", "1: one sound a request")
    seed = fields.get("seed")
    if seed is not None:
        _whole_number(seed, "seed", 0, SOUND_MOST_SEED)
    steps = fields.get("steps")
    if steps is not None:
        _whole_number(steps, "steps", 1, SOUND_MOST_STEPS)
    guidance = fields.get("guidance")
    if guidance is not None and (not _a_number(guidance) or not 0 <= guidance <= SOUND_MOST_GUIDANCE):
        raise InvalidField("guidance", f"a number from 0 to {SOUND_MOST_GUIDANCE}")
    negative = fields.get("negative_prompt")
    if negative is not None and (not isinstance(negative, str) or len(negative) > SOUND_MOST_CHARACTERS):
        raise InvalidField("negative_prompt", f"what not to hear, in words: at most {SOUND_MOST_CHARACTERS} characters")
    return RequestFacts(model=model, kind=SOUND, characters=len(prompt),
                        seconds=float(seconds) if seconds is not None else None)


#: The fields of an enhancement's form (D358), each once: the recording as a file, the
#: model and the format of the answer. Any other is refused by name, never passed over.
ENHANCE_FIELDS = ("file", "model", "response_format")
#: Its formats, and its shortest recording — its longest is the pool's `enhancements.max_seconds`,
#: held by the router.
ENHANCE_FORMATS = ("wav", "flac", "mp3", "opus")
ENHANCE_LEAST_SECONDS = 0.5
#: A form field's name the pool repeats in a refusal: plain letters, digits and `_-[]` only.
_PLAIN_FIELD = re.compile(r"^[A-Za-z0-9_\-\[\]]{1,64}$")


def enhance_facts(content_type: str, body: bytes) -> RequestFacts:
    """A recording to make better (D358), read from its form as transcription's is
    (strictly, D144): its model, and its recording — a file, read from its header and never decoded
    (D253's reader): WAV, FLAC or MP3 by its first bytes, 8 to 48 kHz, one or two channels, at least
    `ENHANCE_LEAST_SECONDS` long. Each refused `InvalidField` naming the field — a link sent in the
    file's place, or any field the form does not take, among them — before any host is chosen."""
    from .. import audio_header

    parts = multipart.parse(content_type, body, max_parts=len(ENHANCE_FIELDS))
    model = multipart.field(parts, "model")
    for part in parts:
        if part.name not in ENHANCE_FIELDS:
            raise InvalidField(part.name if _PLAIN_FIELD.match(part.name) else "(a field not shown)",
                               f"not a field of an enhancement: it takes {', '.join(ENHANCE_FIELDS)}")
    response_format = multipart.field(parts, "response_format")
    if response_format is not None and response_format not in ENHANCE_FORMATS:
        raise InvalidField("response_format", f"one of {', '.join(ENHANCE_FORMATS)}")
    recording = next((part for part in parts if part.name == "file"), None)
    if recording is None or recording.filename is None:
        raise InvalidField("file", "the recording, sent as a file in the form — never a link")
    try:
        heard = audio_header.read(recording.data)
    except audio_header.AudioRefused as refused:
        # The reader's own fixed words, said of a recording rather than a voice's sample.
        raise InvalidField("file", "a WAV, FLAC or MP3 recording of one or two channels at 8 to 48 kHz: "
                           + refused.why.replace("the sample", "the recording")) from None
    if heard.seconds < ENHANCE_LEAST_SECONDS:
        raise InvalidField("file", f"a recording of at least {ENHANCE_LEAST_SECONDS:g} s; it is {heard.seconds:.2f} s")
    return RequestFacts(model=model, kind=ENHANCE, inputs=frozenset({"audio"}), seconds=heard.seconds)


#: The fields of a cutout's form (D3XX), each once: the picture as a file, the model, and what is
#: answered. Any other is refused by name, never passed over.
CUTOUT_FIELDS = ("image", "model", "output")
#: What a cutout answers: the picture with its mask as the alpha (the default), or the mask alone.
CUTOUT_OUTPUTS = ("rgba", "mask")
#: The most bytes a picture to cut out may be — what the engine takes, which carries it as base64
#: within its body's bound; the pool's `max_request_mb` is held first — and the most pixels its
#: header may say, the engine's own bound (the pool's `cutouts.max_pixels` is held by the router).
CUTOUT_MOST_BYTES = 54_000_000
CUTOUT_MOST_PIXELS = 16_000_000
#: The longest a picture's side may be to its shortest (D242's, as the engine holds it).
CUTOUT_SIDES_RATIO = 8


def cutout_facts(content_type: str, body: bytes) -> RequestFacts:
    """A picture to cut out (D3XX), read from its form strictly (D144): its model, what is answered,
    and its picture — a file, read from its header and never decoded: PNG, JPEG or WebP by its first
    bytes, its size said, at most `CUTOUT_MOST_PIXELS`, no side more than `CUTOUT_SIDES_RATIO` times
    the other, one still picture. Each refused `InvalidField` naming the field — a link sent in the
    file's place, or any field the form does not take, among them — before any host is chosen."""
    from .. import video_jobs

    parts = multipart.parse(content_type, body, max_parts=len(CUTOUT_FIELDS))
    model = multipart.field(parts, "model")
    for part in parts:
        if part.name not in CUTOUT_FIELDS:
            raise InvalidField(part.name if _PLAIN_FIELD.match(part.name) else "(a field not shown)",
                               f"not a field of a cutout: it takes {', '.join(CUTOUT_FIELDS)}")
    output = multipart.field(parts, "output")
    if output is not None and output not in CUTOUT_OUTPUTS:
        raise InvalidField("output", f"one of {', '.join(CUTOUT_OUTPUTS)}")
    picture = next((part for part in parts if part.name == "image"), None)
    if picture is None or picture.filename is None:
        raise InvalidField("image", "the picture, sent as a file in the form — never a link")
    data = picture.data
    if not data or len(data) > CUTOUT_MOST_BYTES:
        raise InvalidField("image", f"one picture of at most {CUTOUT_MOST_BYTES // 1_000_000} MB")
    is_webp = data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    if not (is_webp or data.startswith(b"\x89PNG\r\n\x1a\n") or data.startswith(b"\xff\xd8\xff")):
        raise InvalidField("image", "a PNG, JPEG or WebP picture")
    size = video_jobs.picture_size(data)
    if size is None:
        raise InvalidField("image", "a PNG, JPEG or WebP picture whose header says its size")
    width, height = size
    if width * height > CUTOUT_MOST_PIXELS:
        raise InvalidField("image", f"a picture of at most {CUTOUT_MOST_PIXELS:,} pixels; it says {width}×{height}")
    if max(width, height) > CUTOUT_SIDES_RATIO * min(width, height):
        raise InvalidField("image", f"a picture no more than {CUTOUT_SIDES_RATIO} times as long as it is wide")
    if video_jobs.moves(data):
        raise InvalidField("image", "one still picture, not an animated one")
    return RequestFacts(model=model, kind=CUTOUT, pixels=width * height)


def is_form(content_type: str) -> bool:
    return (content_type or "").split(";", 1)[0].strip().lower() == "multipart/form-data"


def upload_facts(content_type: str, body: bytes) -> RequestFacts:
    """The facts of a transcription upload — parsed strictly, refused when it would have to be
    guessed about (`multipart.BadUpload`, D144). Its file is sound by definition."""
    parts = multipart.parse(content_type, body)
    stream = (multipart.field(parts, "stream") or "").strip().lower() == "true"
    return RequestFacts(
        model=multipart.field(parts, "model"), kind=TRANSCRIBE, inputs=frozenset({"audio"}), stream=stream
    )


def facts(path: str, content_type: str, body: bytes) -> RequestFacts:
    if path in TRANSCRIBE_PATHS:
        return upload_facts(content_type, body)
    if path == EDIT_PATH and is_form(content_type):
        return edit_upload_facts(content_type, body)
    if path in IMAGE_PATHS:
        return image_facts(path, body)
    if path in SPEECH_PATHS:
        return speech_facts(body)
    if path in SOUND_PATHS:
        return sound_facts(body)
    if path in ENHANCE_PATHS:
        return enhance_facts(content_type, body)
    if path in CUTOUT_PATHS:
        return cutout_facts(content_type, body)
    return json_facts(path, body)


def rewrite_model(path: str, content_type: str, body: bytes, tag: str) -> tuple[str, bytes]:
    """The model set to `tag`: in place for JSON (`with_model`), or the upload rebuilt in the
    pool's own canonical form, every file's bytes untouched (D144)."""
    if path in TRANSCRIBE_PATHS:
        return multipart.rebuild(multipart.parse(content_type, body), replace={"model": tag})
    if path == EDIT_PATH and is_form(content_type):
        parts = multipart.parse(content_type, body, max_parts=MOST_PICTURES_IN + 24, repeatable=frozenset({"image[]"}))
        return multipart.rebuild(parts, replace={"model": tag})
    return content_type, with_model(body, tag)


def is_streaming(path: str, body: bytes) -> bool:
    """**Defaults to False**, which is the opposite of Ollama's native API.

    In this protocol a response is whole unless the request asked for a stream; in Ollama's own
    API it streams unless the request asked it not to. An adapter serving both surfaces must
    not apply one default to the other — the pool would hold a stream it thinks is a body, or
    frame a body it thinks is a stream.
    """
    if path in IMAGE_PATHS:
        return decode(body).get("stream") is True
    if path in SPEECH_PATHS:
        return decode(body).get("stream_format") == "sse"
    if path in SOUND_PATHS:
        return False  # a sound comes whole (D346); a stream asked for is refused by its translation
    if path in ENHANCE_PATHS:
        return False  # a cleaned recording comes whole (D358); its form takes no `stream`
    if path in CUTOUT_PATHS:
        return False  # a cutout comes whole (D3XX); its form takes no `stream`
    return path in STREAMING_PATHS and bool(decode(body).get("stream", False))


def wants_schema(path: str, body: bytes) -> bool:
    """True only for a *schema*, not for loose JSON mode.

    `{"type": "json_object"}` asks for valid JSON and guarantees nothing about its shape;
    `{"type": "json_schema", ...}` is the one the pool may route on.
    """
    response_format = decode(body).get("response_format")
    if not isinstance(response_format, dict):
        return False
    return response_format.get("type") == "json_schema"


def usage(path: str, tail: bytes) -> tuple[Optional[int], Optional[float]]:
    """Tokens generated, and milliseconds spent generating — **None** for the milliseconds.

    This protocol reports token counts but never how long generation took, so the pool measures
    duration itself. Returning a wall-clock figure here instead would quietly fold queue wait
    into generation time, and deciding a host's worker count turns on telling those apart
    (D67).

    Non-streamed responses carry `usage` in the body. Streamed ones carry it only when the
    request asked with `stream_options.include_usage`, in a final data frame; absent that,
    there is no count to read and the pool says so rather than guessing.
    """
    for frame in _frames_from_tail(tail):
        counts = frame.get("usage")
        if not isinstance(counts, dict):
            continue
        generated = counts.get("completion_tokens")
        if generated is None:
            # An embedding response reports only what it read; nothing was generated.
            continue
        return (int(generated) if isinstance(generated, (int, float)) else None), None
    return None, None


def _frames_from_tail(tail: bytes) -> list[dict[str, Any]]:
    """Every JSON object at the end of a response, newest first.

    Handles both shapes at once: a whole body is one object, and a stream is server-sent
    events whose payloads are prefixed with `data: `. The tail may begin mid-frame, so a line
    that will not parse is skipped rather than failing the read.
    """
    found = []
    for line in reversed(tail.splitlines()):
        line = line.strip()
        if line.startswith(b"data:"):
            line = line[len(b"data:"):].strip()
        if line == b"[DONE]" or not line.startswith(b"{"):
            continue
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            found.append(parsed)
    if not found and tail.strip().startswith(b"{"):
        try:
            whole = json.loads(tail)
        except ValueError:
            return found
        if isinstance(whole, dict):
            found.append(whole)
    return found


def keepalive_frame(path: str) -> Optional[bytes]:
    """A server-sent-events comment: the one frame this protocol defines as ignorable (D62).

    While the pool holds a response until it is whole, an intermediary with an idle timeout may
    cut the connection. A client parsing SSE discards a line beginning with `:` by
    specification, so this is safe to send in a way Ollama's newline-delimited JSON has no
    equivalent for. Only on paths that actually stream — on a whole-body path any bytes at all
    would corrupt the response.
    """
    return b": keep-alive\n\n" if path in STREAMING_PATHS else None
