"""Between OpenAI's Chat Completions and Anthropic's Messages formats (S12).

The pool passes a request through untouched wherever the chosen host speaks its format. Only
where it does not — Claude asked in OpenAI's format, GPT in Anthropic's — is the request
translated on the way in, and the answer, stream included, on the way out. Each direction is a
closed mapping: a field it knows is carried, or refused by name.

**Nothing is dropped without a word.** A request carrying what the other format cannot say —
Anthropic's thinking, PDF documents, citations or server tools to an OpenAI-format host; an
OpenAI field with no Anthropic meaning — is refused (`Unsupported`), unless the app asked for
what cannot be carried to be dropped (`X-GPM-Unsupported: drop`); then the dropped fields are
named in the answer's `X-GPM-Dropped`. A cache mark is not refused: its meaning — cache this — is
what an OpenAI-format provider does by itself.

Usage and cost are read from the provider's own answer before it is translated back; the
translated answer carries the counts in the app's format.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import time
import uuid
from typing import Any, Optional

from .engines import anthropic_api

CHAT_PATH = "/v1/chat/completions"
MESSAGES_PATH = anthropic_api.MESSAGES_PATH
#: A picture asked for in OpenAI's format, and a trained model's own path (S21): one direction
#: only — a text-to-image build on the pool's own machines answers OpenAI's picture path; a
#: `predict` request is never sent to a hosted picture API.
IMAGES_PATH = "/v1/images/generations"
#: A picture made from pictures sent in (D242): the same build's `predict`, its `images` input.
EDIT_PATH = "/v1/images/edits"
PICTURE_PATHS = frozenset({IMAGES_PATH, EDIT_PATH})
PREDICT_PATH = "/v1/predict"

#: Output a request that names no limit may generate, where the target format requires one
#: (Anthropic's `max_tokens` is required).
DEFAULT_MAX_TOKENS = 4096


class Unsupported(ValueError):
    """What a request carries that the other format cannot say."""

    def __init__(self, fields: list[str]):
        super().__init__(", ".join(fields))
        self.fields = fields


def peer(path: str) -> Optional[str]:
    """The path a request on this one is translated to, where one exists."""
    return {CHAT_PATH: MESSAGES_PATH, MESSAGES_PATH: CHAT_PATH, IMAGES_PATH: PREDICT_PATH,
            EDIT_PATH: PREDICT_PATH}.get(path)


def _dumps(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sse(event: Optional[str], data: Any) -> bytes:
    head = f"event: {event}\n".encode() if event else b""
    return head + b"data: " + (data if isinstance(data, bytes) else _dumps(data)) + b"\n\n"


class _Missing:
    def __init__(self, lenient: bool):
        self.lenient = lenient
        self.fields: list[str] = []

    def add(self, name: str) -> None:
        if name not in self.fields:
            self.fields.append(name)

    def done(self) -> list[str]:
        if self.fields and not self.lenient:
            raise Unsupported(self.fields)
        return self.fields


# ====================================================================================
# OpenAI's Chat Completions -> Anthropic's Messages (an OpenAI-format app, Claude's API)
# ====================================================================================

#: OpenAI request fields carried, and those with no Anthropic meaning that are harmless when
#: they say the default.
_OA_CARRIED = {"model", "messages", "max_tokens", "max_completion_tokens", "temperature", "top_p", "stop",
               "stream", "stream_options", "tools", "tool_choice", "parallel_tool_calls", "user", "metadata",
               "response_format"}
_OA_DEFAULTS = {"n": 1, "presence_penalty": 0, "frequency_penalty": 0, "logprobs": False}


def _image_source(url: str) -> dict[str, Any]:
    if url.startswith("data:") and ";base64," in url:
        media, data = url[len("data:"):].split(";base64,", 1)
        return {"type": "base64", "media_type": media, "data": data}
    return {"type": "url", "url": url}


def _oa_content(content: Any, missing: _Missing, where: str) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks: list[dict[str, Any]] = []
    for part in content if isinstance(content, list) else []:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text":
            blocks.append({"type": "text", "text": part.get("text", "")})
        elif kind == "image_url":
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, dict) else image
            if isinstance(url, str):
                blocks.append({"type": "image", "source": _image_source(url)})
        else:
            missing.add(f"{where} content part {kind!r}")
    return blocks


def openai_to_anthropic_request(body: bytes, *, lenient: bool = False,
                                default_max_tokens: int = DEFAULT_MAX_TOKENS) -> tuple[bytes, list[str]]:
    """An OpenAI chat request as an Anthropic Messages request, and what was dropped."""
    request = json.loads(body)
    missing = _Missing(lenient)
    for key, value in request.items():
        if key in _OA_CARRIED:
            continue
        if key in _OA_DEFAULTS and value in (None, _OA_DEFAULTS[key]):
            continue
        missing.add(key)
    system: list[dict[str, Any]] = []
    messages: list[dict[str, Any]] = []

    def add(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].extend(blocks)  # one turn: Anthropic's turns alternate
        else:
            messages.append({"role": role, "content": list(blocks)})

    for message in request.get("messages") or []:
        role = message.get("role")
        if role in ("system", "developer"):
            system += [b for b in _oa_content(message.get("content"), missing, role) if b["type"] == "text"]
        elif role == "user":
            add("user", _oa_content(message.get("content"), missing, "user"))
        elif role == "assistant":
            blocks = _oa_content(message.get("content"), missing, "assistant")
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                try:
                    arguments = json.loads(function.get("arguments") or "{}")
                except ValueError:
                    arguments = {}
                blocks.append({"type": "tool_use", "id": call.get("id") or f"toolu_{uuid.uuid4().hex[:20]}",
                               "name": function.get("name", ""), "input": arguments})
            add("assistant", blocks)
        elif role == "tool":
            content = message.get("content")
            result = content if isinstance(content, str) else [
                b for b in _oa_content(content, missing, "tool") if b["type"] in ("text", "image")]
            add("user", [{"type": "tool_result", "tool_use_id": message.get("tool_call_id", ""), "content": result}])
        else:
            missing.add(f"message role {role!r}")
    out: dict[str, Any] = {"model": request.get("model")}
    if system:
        out["system"] = system
    out["messages"] = messages
    # The first of the two that is a positive whole number, as the router reads it for its hold (D166).
    limits = [request.get(k) for k in ("max_completion_tokens", "max_tokens")]
    out["max_tokens"] = next((v for v in limits if isinstance(v, int) and not isinstance(v, bool) and v > 0),
                             default_max_tokens)
    for key in ("temperature", "top_p"):
        if request.get(key) is not None:
            out[key] = request[key]
    stop = request.get("stop")
    if stop:
        out["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
    if request.get("stream") is True:
        out["stream"] = True
    tools = request.get("tools")
    if tools:
        out["tools"] = []
        for tool in tools:
            function = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(function, dict) or tool.get("type") != "function":
                missing.add(f"tool type {tool.get('type') if isinstance(tool, dict) else tool!r}")
                continue
            out["tools"].append({"name": function.get("name", ""), "description": function.get("description", ""),
                                 "input_schema": function.get("parameters") or {"type": "object", "properties": {}}})
    choice = request.get("tool_choice")
    if choice is not None:
        if choice == "auto":
            out["tool_choice"] = {"type": "auto"}
        elif choice == "none":
            out["tool_choice"] = {"type": "none"}
        elif choice == "required":
            out["tool_choice"] = {"type": "any"}
        elif isinstance(choice, dict) and isinstance(choice.get("function"), dict):
            out["tool_choice"] = {"type": "tool", "name": choice["function"].get("name", "")}
        else:
            missing.add("tool_choice")
    if request.get("parallel_tool_calls") is False:
        out.setdefault("tool_choice", {"type": "auto"})["disable_parallel_tool_use"] = True
    if isinstance(request.get("user"), str):
        out["metadata"] = {"user_id": request["user"]}
    shaped = _output_format(request.get("response_format"), missing)
    if shaped is not None:
        out["output_config"] = {"format": shaped}
    return _dumps(out), missing.done()


def _output_format(response_format: Any, missing: _Missing) -> Optional[dict[str, Any]]:
    """OpenAI's `response_format` as Anthropic's structured output (D374): a JSON schema
    becomes `output_config.format`, which the provider holds the answer's text to — whatever
    `strict` said, which only ever asks for more. Plain text is the default and says nothing.
    `json_object` (any JSON at all) has no counterpart there, and is refused by name."""
    if response_format is None:
        return None
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    if kind == "text":
        return None
    if kind == "json_schema":
        spec = response_format.get("json_schema")
        schema = spec.get("schema") if isinstance(spec, dict) else None
        if isinstance(schema, dict):
            return {"type": "json_schema", "schema": schema}
        missing.add("response_format json_schema without a schema object")
        return None
    missing.add(f"response_format {kind!r}")
    return None


_FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "tool_use": "tool_calls",
           "refusal": "content_filter", "pause_turn": "stop", "model_context_window_exceeded": "length"}


def _oa_usage(usage: dict[str, Any]) -> dict[str, Any]:
    read = int(usage.get("cache_read_input_tokens") or 0)
    written = int(usage.get("cache_creation_input_tokens") or 0)
    prompt = int(usage.get("input_tokens") or 0) + read + written
    completion = int(usage.get("output_tokens") or 0)
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
            "prompt_tokens_details": {"cached_tokens": read, "cache_write_tokens": written}}


def anthropic_to_openai_response(body: bytes) -> bytes:
    """A whole Anthropic Messages answer as an OpenAI chat completion."""
    answer = json.loads(body)
    text = "".join(block.get("text", "") for block in answer.get("content") or [] if block.get("type") == "text")
    calls = [{"id": block.get("id"), "type": "function",
              "function": {"name": block.get("name"), "arguments": json.dumps(block.get("input") or {})}}
             for block in answer.get("content") or [] if block.get("type") == "tool_use"]
    message: dict[str, Any] = {"role": "assistant", "content": text or (None if calls else "")}
    if calls:
        message["tool_calls"] = calls
    return _dumps({
        "id": "chatcmpl-" + str(answer.get("id") or uuid.uuid4().hex), "object": "chat.completion",
        "created": int(time.time()), "model": answer.get("model"),
        "choices": [{"index": 0, "message": message, "finish_reason": _FINISH.get(answer.get("stop_reason"), "stop")}],
        "usage": _oa_usage(answer.get("usage") or {}),
    })


class _SSE:
    """Server-sent events, a frame at a time, however the bytes were split."""

    def __init__(self) -> None:
        self.pending = b""

    def frames(self, chunk: bytes) -> list[tuple[Optional[str], bytes]]:
        self.pending += chunk.replace(b"\r\n", b"\n")
        found = []
        while b"\n\n" in self.pending:
            raw, self.pending = self.pending.split(b"\n\n", 1)
            event, data = None, []
            for line in raw.split(b"\n"):
                if line.startswith(b"event:"):
                    event = line[len(b"event:"):].strip().decode()
                elif line.startswith(b"data:"):
                    data.append(line[len(b"data:"):].strip())
            if data:
                found.append((event, b"\n".join(data)))
        return found


class AnthropicToOpenAIStream:
    """An Anthropic Messages stream, rewritten as OpenAI chat-completion chunks as it arrives."""

    def __init__(self, include_usage: bool):
        self.sse = _SSE()
        self.include_usage = include_usage
        self.id = "chatcmpl-" + uuid.uuid4().hex
        self.model: Optional[str] = None
        self.created = int(time.time())
        self.usage: dict[str, Any] = {}
        self.tools: dict[int, int] = {}  # content block index -> tool call index
        self.finish: Optional[str] = None

    def _chunk(self, delta: dict[str, Any], finish: Optional[str] = None) -> bytes:
        return _sse(None, {"id": self.id, "object": "chat.completion.chunk", "created": self.created,
                           "model": self.model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    def feed(self, chunk: bytes) -> bytes:
        out = bytearray()
        for _, data in self.sse.frames(chunk):
            try:
                event = json.loads(data)
            except ValueError:
                continue
            kind = event.get("type")
            if kind == "message_start":
                message = event.get("message") or {}
                self.model = message.get("model")
                self.usage.update(message.get("usage") or {})
                out += self._chunk({"role": "assistant", "content": ""})
            elif kind == "content_block_start":
                block = event.get("content_block") or {}
                if block.get("type") == "tool_use":
                    at = self.tools[event.get("index", 0)] = len(self.tools)
                    out += self._chunk({"tool_calls": [{"index": at, "id": block.get("id"), "type": "function",
                                                        "function": {"name": block.get("name"), "arguments": ""}}]})
            elif kind == "content_block_delta":
                delta = event.get("delta") or {}
                if delta.get("type") == "text_delta":
                    out += self._chunk({"content": delta.get("text", "")})
                elif delta.get("type") == "input_json_delta" and event.get("index", 0) in self.tools:
                    out += self._chunk({"tool_calls": [{"index": self.tools[event["index"]],
                                                        "function": {"arguments": delta.get("partial_json", "")}}]})
            elif kind == "message_delta":
                self.usage.update({k: v for k, v in (event.get("usage") or {}).items() if v is not None})
                reason = (event.get("delta") or {}).get("stop_reason")
                if reason:
                    self.finish = _FINISH.get(reason, "stop")
            elif kind == "message_stop":
                out += self._chunk({}, self.finish or "stop")
                if self.include_usage:
                    out += _sse(None, {"id": self.id, "object": "chat.completion.chunk", "created": self.created,
                                       "model": self.model, "choices": [], "usage": _oa_usage(self.usage)})
                out += b"data: [DONE]\n\n"
            elif kind == "error":
                out += _sse(None, {"error": _openai_error_of(event.get("error") or {})})
        return bytes(out)

    def finish_stream(self) -> bytes:
        return b""


# ====================================================================================
# Anthropic's Messages -> OpenAI's Chat Completions (an Anthropic-SDK app, an OpenAI-format host)
# ====================================================================================

_AO_CARRIED = {"model", "messages", "system", "max_tokens", "temperature", "top_p", "stop_sequences", "stream",
               "tools", "tool_choice", "metadata", "cache_control"}


def _ao_blocks(content: Any, missing: _Missing, where: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]],
                                                                     list[dict[str, Any]]]:
    """(content parts, tool calls, tool results) of one Anthropic turn's content."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}], [], []
    parts, calls, results = [], [], []
    for block in content if isinstance(content, list) else []:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text":
            parts.append({"type": "text", "text": block.get("text", "")})
        elif kind == "image":
            source = block.get("source") or {}
            if source.get("type") == "base64":
                parts.append({"type": "image_url", "image_url": {
                    "url": f"data:{source.get('media_type', 'image/png')};base64,{source.get('data', '')}"}})
            elif source.get("type") == "url":
                parts.append({"type": "image_url", "image_url": {"url": source.get("url", "")}})
            else:
                missing.add(f"{where} image source {source.get('type')!r}")
        elif kind == "tool_use":
            calls.append({"id": block.get("id"), "type": "function",
                          "function": {"name": block.get("name"), "arguments": json.dumps(block.get("input") or {})}})
        elif kind == "tool_result":
            inner = block.get("content")
            if isinstance(inner, list):
                text = "".join(b.get("text", "") for b in inner if isinstance(b, dict) and b.get("type") == "text")
                if any(isinstance(b, dict) and b.get("type") != "text" for b in inner):
                    missing.add(f"{where} tool_result content other than text")
            else:
                text = inner if isinstance(inner, str) else ""
            results.append({"role": "tool", "tool_call_id": block.get("tool_use_id", ""), "content": text})
        else:
            missing.add(f"{where} content block {kind!r}")
    return parts, calls, results


def _plain(parts: list[dict[str, Any]]) -> Any:
    if all(part["type"] == "text" for part in parts):
        return "".join(part["text"] for part in parts)
    return parts


def anthropic_to_openai_request(body: bytes, *, lenient: bool = False) -> tuple[bytes, list[str]]:
    """An Anthropic Messages request as an OpenAI chat request, and what was dropped."""
    request = json.loads(body)
    missing = _Missing(lenient)
    for key in request:
        if key not in _AO_CARRIED:
            missing.add(key)
    messages: list[dict[str, Any]] = []
    system = request.get("system")
    if system:
        text = system if isinstance(system, str) else "".join(
            b.get("text", "") for b in system if isinstance(b, dict) and b.get("type") == "text")
        messages.append({"role": "system", "content": text})
    for message in request.get("messages") or []:
        role = message.get("role")
        parts, calls, results = _ao_blocks(message.get("content"), missing, role or "message")
        if role == "user":
            messages.extend(results)  # a tool's answer comes before what the user says next
            if parts:
                messages.append({"role": "user", "content": _plain(parts)})
        elif role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": _plain(parts) if parts else None}
            if calls:
                entry["tool_calls"] = calls
            messages.append(entry)
        else:
            missing.add(f"message role {role!r}")
    out: dict[str, Any] = {"model": request.get("model"), "messages": messages}
    if isinstance(request.get("max_tokens"), int):
        out["max_completion_tokens"] = request["max_tokens"]
    for key in ("temperature", "top_p"):
        if request.get(key) is not None:
            out[key] = request[key]
    if request.get("stop_sequences"):
        out["stop"] = list(request["stop_sequences"])
    if request.get("stream") is True:
        out["stream"] = True
        out["stream_options"] = {"include_usage": True}  # the counts this stream is charged by (D166)
    tools = request.get("tools")
    if tools:
        out["tools"] = []
        for tool in tools:
            if not isinstance(tool, dict) or "input_schema" not in tool or tool.get("type") not in (None, "custom"):
                missing.add(f"tool {tool.get('type') or tool.get('name') if isinstance(tool, dict) else tool!r}")
                continue
            out["tools"].append({"type": "function", "function": {
                "name": tool.get("name", ""), "description": tool.get("description", ""),
                "parameters": tool.get("input_schema") or {"type": "object", "properties": {}}}})
    choice = request.get("tool_choice")
    if isinstance(choice, dict):
        kind = choice.get("type")
        if kind == "auto":
            out["tool_choice"] = "auto"
        elif kind == "any":
            out["tool_choice"] = "required"
        elif kind == "none":
            out["tool_choice"] = "none"
        elif kind == "tool":
            out["tool_choice"] = {"type": "function", "function": {"name": choice.get("name", "")}}
        else:
            missing.add("tool_choice")
        if choice.get("disable_parallel_tool_use"):
            out["parallel_tool_calls"] = False
    metadata = request.get("metadata")
    if isinstance(metadata, dict) and isinstance(metadata.get("user_id"), str):
        out["user"] = metadata["user_id"]
    return _dumps(out), missing.done()


_STOP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use", "function_call": "tool_use",
         "content_filter": "refusal"}


def _an_usage(usage: dict[str, Any]) -> dict[str, Any]:
    details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    cached = int(details.get("cached_tokens") or usage.get("cached_tokens") or 0)
    written = int(details.get("cache_write_tokens") or 0)
    prompt = int(usage.get("prompt_tokens") or 0)
    return {"input_tokens": max(0, prompt - cached - written), "output_tokens": int(usage.get("completion_tokens") or 0),
            "cache_read_input_tokens": cached, "cache_creation_input_tokens": written}


def openai_to_anthropic_response(body: bytes) -> bytes:
    """A whole OpenAI chat completion as an Anthropic Messages answer."""
    answer = json.loads(body)
    choice = (answer.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content: list[dict[str, Any]] = []
    if message.get("content"):
        content.append({"type": "text", "text": message["content"]})
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except ValueError:
            arguments = {}
        content.append({"type": "tool_use", "id": call.get("id"), "name": function.get("name"), "input": arguments})
    return _dumps({
        "id": "msg_" + str(answer.get("id") or uuid.uuid4().hex), "type": "message", "role": "assistant",
        "model": answer.get("model"), "content": content,
        "stop_reason": _STOP.get(choice.get("finish_reason"), "end_turn"), "stop_sequence": None,
        "usage": _an_usage(answer.get("usage") or {}),
    })


class OpenAIToAnthropicStream:
    """OpenAI chat-completion chunks, rewritten as an Anthropic Messages stream as they arrive."""

    def __init__(self) -> None:
        self.sse = _SSE()
        self.started = False
        self.model: Optional[str] = None
        self.block: Optional[int] = None      # the content block open now
        self.block_kind: Optional[str] = None
        self.blocks = 0
        self.tools: dict[int, int] = {}       # tool call index -> content block index
        self.stop: Optional[str] = None
        self.usage: dict[str, Any] = {}
        self.ended = False

    def _start(self, model: Optional[str]) -> bytes:
        self.started, self.model = True, model
        return _sse("message_start", {"type": "message_start", "message": {
            "id": "msg_" + uuid.uuid4().hex, "type": "message", "role": "assistant", "model": model,
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0}}})

    def _close(self) -> bytes:
        if self.block is None:
            return b""
        at, self.block, self.block_kind = self.block, None, None
        return _sse("content_block_stop", {"type": "content_block_stop", "index": at})

    def _open(self, kind: str, block: dict[str, Any]) -> bytes:
        out = self._close()
        self.block, self.block_kind = self.blocks, kind
        self.blocks += 1
        return out + _sse("content_block_start", {"type": "content_block_start", "index": self.block,
                                                  "content_block": block})

    def _end(self) -> bytes:
        if self.ended:
            return b""
        self.ended = True
        out = b"" if self.started else self._start(self.model)
        out += self._close()
        out += _sse("message_delta", {"type": "message_delta",
                                      "delta": {"stop_reason": self.stop or "end_turn", "stop_sequence": None},
                                      "usage": _an_usage(self.usage)})
        return out + _sse("message_stop", {"type": "message_stop"})

    def feed(self, chunk: bytes) -> bytes:
        out = bytearray()
        for _, data in self.sse.frames(chunk):
            if data == b"[DONE]":
                out += self._end()
                continue
            try:
                event = json.loads(data)
            except ValueError:
                continue
            if "error" in event and "choices" not in event:
                out += _sse("error", {"type": "error", "error": _anthropic_error_of(event.get("error") or {})})
                continue
            if not self.started:
                out += self._start(event.get("model"))
            if isinstance(event.get("usage"), dict):
                self.usage = event["usage"]
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    if self.block_kind != "text":
                        out += self._open("text", {"type": "text", "text": ""})
                    out += _sse("content_block_delta", {"type": "content_block_delta", "index": self.block,
                                                        "delta": {"type": "text_delta", "text": delta["content"]}})
                for call in delta.get("tool_calls") or []:
                    at = call.get("index", 0)
                    function = call.get("function") or {}
                    if at not in self.tools:
                        out += self._open("tool_use", {"type": "tool_use", "id": call.get("id"),
                                                       "name": function.get("name"), "input": {}})
                        self.tools[at] = self.block
                    if function.get("arguments"):
                        out += _sse("content_block_delta", {"type": "content_block_delta", "index": self.tools[at],
                                                            "delta": {"type": "input_json_delta",
                                                                      "partial_json": function["arguments"]}})
                if choice.get("finish_reason"):
                    self.stop = _STOP.get(choice["finish_reason"], "end_turn")
        return bytes(out)

    def finish_stream(self) -> bytes:
        """A stream that ended without `[DONE]` still ends as this format says one does."""
        return self._end() if self.started else b""


# ====================================================================================
# OpenAI's picture request -> a text-to-image build's `predict` (S21)
# ====================================================================================

#: The sizes a text-to-image build draws (its task's `predict` inputs, pytorch_tasks.json).
_SIDE_LEAST, _SIDE_MOST, _SIDE_STEP = 64, 2048, 16
#: OpenAI picture fields that need nothing carried when they say this.
_IMAGE_DEFAULTS = {"n": (1,), "quality": ("auto", "standard"), "output_format": ("png",), "background": ("auto",),
                   "moderation": ("auto", "low"), "response_format": ("b64_json", "url"), "partial_images": (0,),
                   "size": ("auto",)}
#: Fields with no meaning for a picture drawn on the pool's machines, harmless to leave out.
_IMAGE_HARMLESS = frozenset({"user"})
#: Fields some providers take that a text-to-image build takes too, under its own name.
_IMAGE_CARRIED = {"seed": "seed", "negative_prompt": "negative_prompt", "steps": "steps"}


def _side(text: str) -> Optional[int]:
    try:
        side = int(text)
    except ValueError:
        return None
    return side if _SIDE_LEAST <= side <= _SIDE_MOST and side % _SIDE_STEP == 0 else None


#: Fields of an edit that carry a picture other than `images`: OpenAI's form names as JSON, its mask.
_EDIT_PICTURE_FIELDS = ("image", "image[]", "input_image", "input_references", "mask")


def _reference_pictures(value: Any) -> list[str]:
    """An edit's `images` as a build's `images` input (D242): each picture's base64, from the
    `data:` address it was sent in. Refused as a whole where one is anything else — a link, a file
    of a provider's — since a build drawing from fewer pictures than were sent draws another
    picture."""
    if not isinstance(value, list) or not value:
        raise Unsupported(["no pictures to draw from (name each in `images`, as `{\"image_url\": \"data:...\"}`)"])
    pictures: list[str] = []
    for item in value:
        url = item.get("image_url") if isinstance(item, dict) else None
        url = url.get("url") if isinstance(url, dict) else url
        if not isinstance(url, str) or not url.startswith("data:") or ";base64," not in url:
            raise Unsupported(["a picture not sent inside the request (send each as a `data:` address)"])
        pictures.append(url.split(";base64,", 1)[1])
    return pictures


def images_to_predict_request(body: bytes, *, lenient: bool = False, edit: bool = False,
                              steps: Optional[int] = None) -> tuple[bytes, list[str]]:
    """`{"model", "prompt", "size", ...}` as a text-to-image build's `{"model", "inputs"}` — with
    `edit`, the pictures sent in as its `images` (D242). A request asking for a stream is refused
    even when the app allows drops: a picture drawn here comes whole, and a client reading events
    would wait for ever. So are an edit sent as a form, and one whose pictures are not inside it.
    `steps` is what the build's catalog entry draws at, asked where the request carries none of its
    own (D327)."""
    try:
        asked = json.loads(body)
    except ValueError:
        if edit:
            raise Unsupported(["a form upload (send the edit as JSON, its pictures as `data:` addresses "
                               "in `images`)"]) from None
        raise
    if not isinstance(asked, dict):
        raise ValueError("the body is not a JSON object")
    if asked.get("stream") is True:
        raise Unsupported(["stream (a picture drawn on the pool's machines comes whole)"])
    missing = _Missing(lenient)
    prompt = asked.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("`prompt` is the text to draw")
    inputs: dict[str, Any] = {"prompt": prompt}
    if edit:
        inputs["images"] = _reference_pictures(asked.get("images"))
        # A picture sent any other way is never dropped, even where the app allows drops: a build
        # drawing from fewer pictures than were sent, or without the mask, draws another picture.
        others = sorted(key for key in _EDIT_PICTURE_FIELDS if asked.get(key) is not None)
        if others:
            raise Unsupported([f"{key} (a build here draws from whole pictures named in `images`, and words)"
                               for key in others])
    for key, value in asked.items():
        if key in ("model", "prompt", "stream") or key in _IMAGE_HARMLESS or (edit and key == "images"):
            continue
        if key in _IMAGE_CARRIED and isinstance(value, (int, str)) and not isinstance(value, bool):
            inputs[_IMAGE_CARRIED[key]] = value
        elif key == "size" and isinstance(value, str) and value not in _IMAGE_DEFAULTS["size"]:
            width, _, height = value.lower().partition("x")
            w, h = _side(width), _side(height)
            if w is None or h is None:
                missing.add(f"size {value!r} (drawn here from {_SIDE_LEAST} to {_SIDE_MOST} in steps of {_SIDE_STEP})")
            else:
                inputs["width"], inputs["height"] = w, h
        elif key in _IMAGE_DEFAULTS and value in _IMAGE_DEFAULTS[key]:
            continue
        elif key == "n":
            missing.add("n (one picture to a request on the pool's machines)")
        elif key == "input_fidelity" and value in ("low", "high"):
            continue  # how closely a hosted model keeps to the pictures sent: no setting of a build's
        else:
            missing.add(key)
    dropped = missing.done()
    if steps is not None and "steps" not in inputs:
        inputs["steps"] = steps
    return _dumps({"model": asked.get("model"), "inputs": inputs}), dropped


def predict_to_images_response(body: bytes) -> bytes:
    """A text-to-image build's answer as OpenAI's: its picture, inline, and its size."""
    answer = json.loads(body)
    outputs = answer.get("outputs") if isinstance(answer, dict) else None
    if not isinstance(outputs, dict) or not isinstance(outputs.get("image"), str):
        raise ValueError("the build's answer holds no picture")
    out: dict[str, Any] = {"created": int(time.time()), "data": [{"b64_json": outputs["image"]}], "output_format": "png"}
    if isinstance(outputs.get("width"), int) and isinstance(outputs.get("height"), int):
        out["size"] = f"{outputs['width']}x{outputs['height']}"
    return _dumps(out)


# ====================================================================================
# OpenAI's chat request -> a build that answers in words (`predict`, D243)
# ====================================================================================

#: What the build is asked to do, said beside `model` and `inputs`.
ANSWER = "answer"
#: The most such a build generates for one answer (its task's shape, pytorch_tasks.json): an app's
#: limit above it is carried as this — a limit is the most, never a promise.
ANSWER_MOST_TOKENS = 2048
#: Chat fields that need nothing carried when they say this.
_ANSWER_DEFAULTS = {"n": (1,), "stream": (False,), "stream_options": (None,), "tools": (None, []),
                    "tool_choice": (None, "none"), "response_format": (None, {"type": "text"}),
                    "parallel_tool_calls": (True, False), "logprobs": (None, False), "stop": (None,)}
_ANSWER_HARMLESS = frozenset({"user", "metadata", "store"})


def _answer_parts(content: Any, role: str, missing: _Missing) -> tuple[str, list[str], Optional[str]]:
    """A message's words, its pictures and its clip (base64, from the `data:` addresses they were
    sent in). A picture or a clip sent any other way is refused whatever the app allows: an answer
    about fewer pictures than were sent is an answer about something else."""
    if content is None:
        return "", [], None
    if isinstance(content, str):
        return content, [], None
    if not isinstance(content, list):
        raise ValueError(f"a {role} message's `content` is text or a list of parts")
    words: list[str] = []
    pictures: list[str] = []
    clips: list[str] = []
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text" and isinstance(part.get("text"), str):
            words.append(part["text"])
        elif kind in ("image_url", "video_url"):
            url = part.get(kind)
            url = url.get("url") if isinstance(url, dict) else url
            what = "picture" if kind == "image_url" else "clip"
            if not isinstance(url, str) or not url.startswith("data:") or ";base64," not in url:
                raise Unsupported([f"a {what} not sent inside the request (send each as a `data:` address)"])
            if role != "user":
                raise Unsupported([f"a {what} in a {role} message"])
            (pictures if kind == "image_url" else clips).append(url.split(";base64,", 1)[1])
        else:
            raise Unsupported([f"a {role} message's content part {kind!r}"])
    if len(clips) > 1:
        raise Unsupported(["more than one clip in a message (a build reads one clip a conversation)"])
    return "\n".join(words), pictures, (clips[0] if clips else None)


def chat_to_answer_request(body: bytes, *, lenient: bool = False, default_max_tokens: int = DEFAULT_MAX_TOKENS,
                           name_clip_sound: bool = False) -> tuple[bytes, list[str]]:
    """An OpenAI chat request as `{"model", "ask": "answer", "inputs": {"messages", "max_tokens"}}`
    for a build that answers in words about what it is shown (D243) — a user message's clip, a
    `video_url` part, as its `video` (D334). A stream, a tool, a picture or clip
    not inside the request, or a message of a role it does not read is refused whatever the app
    allows; a sampling setting is refused by name, or dropped where the app allows: such a build
    answers the same to the same. `name_clip_sound`: a clip's sound, which such a build never reads,
    is named among what was dropped — for every clip, since the pool does not read one to know
    whether it has any; never among what a strict request is refused for."""
    asked = json.loads(body)
    if not isinstance(asked, dict):
        raise ValueError("the body is not a JSON object")
    if asked.get("stream"):
        # Anything a reader takes for a stream, not `true` alone: never dropped into a whole answer.
        raise Unsupported(["stream (this build's answer comes whole)"])
    if asked.get("tools") or asked.get("functions"):
        raise Unsupported(["tools (this build answers in words; it calls nothing)"])
    said = asked.get("messages")
    if not isinstance(said, list) or not said:
        raise ValueError("`messages` is the conversation to answer")
    messages: list[dict[str, Any]] = []
    for message in said:
        role = message.get("role") if isinstance(message, dict) else None
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant"):
            raise Unsupported([f"a message of role {role!r}"])
        if message.get("tool_calls"):
            raise Unsupported(["an assistant message that calls tools"])
        words, pictures, clip = _answer_parts(message.get("content"), role, _Missing(lenient))
        messages.append({"role": role, "content": words, **({"images": pictures} if pictures else {}),
                         **({"video": clip} if clip is not None else {})})
    missing = _Missing(lenient)
    limit = asked.get("max_completion_tokens", asked.get("max_tokens"))
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("`max_tokens` is a whole number of at least 1")
    for key, value in asked.items():
        if key in ("model", "messages", "max_tokens", "max_completion_tokens", "functions") or key in _ANSWER_HARMLESS:
            continue
        if key in _ANSWER_DEFAULTS and value in _ANSWER_DEFAULTS[key]:
            continue
        missing.add(key)
    dropped = missing.done()
    if name_clip_sound and any("video" in message for message in messages):
        dropped = [*dropped, "audio"]
    # No limit named is the build's own; one above the most it generates is carried as that most.
    inputs: dict[str, Any] = {"messages": messages}
    if limit is not None:
        inputs["max_tokens"] = min(limit, ANSWER_MOST_TOKENS)
    return _dumps({"model": asked.get("model"), "ask": ANSWER, "inputs": inputs}), dropped


def answer_to_chat_response(body: bytes, model: str) -> bytes:
    """Such a build's answer as an OpenAI chat completion, with its counts as the usage."""
    answer = json.loads(body)
    outputs = answer.get("outputs") if isinstance(answer, dict) else None
    if not isinstance(outputs, dict) or not isinstance(outputs.get("text"), str):
        raise ValueError("the build's answer holds no words")
    prompt = outputs.get("prompt_tokens") if isinstance(outputs.get("prompt_tokens"), int) else 0
    completion = outputs.get("completion_tokens") if isinstance(outputs.get("completion_tokens"), int) else 0
    return _dumps({
        "id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": outputs["text"]},
                     "finish_reason": "length" if outputs.get("stopped") == "length" else "stop"}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}})


class _Whole:
    """An answer that is no stream, handed to code that reads one: passed on as it came."""

    def feed(self, chunk: bytes) -> bytes:
        return chunk

    def final_tail(self) -> bytes:
        return b""

    def finish_stream(self) -> bytes:
        return b""


class AnswerTranslation:
    """One chat request carried to a build that answers through its `predict`, and back (D243)."""

    target_path = PREDICT_PATH

    def __init__(self, source_path: str, tag: str, *, lenient: bool, default_max_tokens: int = DEFAULT_MAX_TOKENS):
        self.source_path, self.tag, self.lenient = source_path, tag, lenient
        self.default_max_tokens = default_max_tokens
        self.dropped: list[str] = []
        self.include_usage = False

    def request(self, body: bytes) -> bytes:
        # A clip's sound is never read, and said so (D334).
        out, self.dropped = chat_to_answer_request(body, lenient=self.lenient, default_max_tokens=self.default_max_tokens,
                                                   name_clip_sound=True)
        return out

    def response(self, body: bytes) -> bytes:
        return answer_to_chat_response(body, self.tag)

    def stream(self) -> Any:
        # Never reached: a request that asks for a stream is refused as it is translated. An
        # answer passed through whole, should a reader of streams ever ask.
        return _Whole()

    def error(self, body: bytes) -> bytes:
        return error_into(CHAT_PATH, body)


def answer_unsupported(body: bytes) -> list[str]:
    """What a chat request carries that such a build cannot take, without translating it for a host."""
    try:
        return chat_to_answer_request(body, lenient=True)[1]
    except Unsupported as refused:
        return refused.fields
    except (ValueError, TypeError, AttributeError):
        return ["the body"]


# ====================================================================================
# OpenAI's speech request -> a text-to-speech build's speech path (S24, D268, D269)
# ====================================================================================

#: OpenAI's speech path, and the path a pytorch speech build is asked on: its own, never
#: `/v1/predict`, which a speech build refuses (D268).
SPEECH_PATH = "/v1/audio/speech"
BUILD_SPEECH_PATH = "/v1/speech"
#: The formats a speech build encodes (its task's `format` input), each as the answer's type.
#: OpenAI's `aac` is not among them: nothing in the engine's locked set writes it (D269).
SPEECH_MEDIA_TYPES = {"mp3": "audio/mpeg", "opus": "audio/ogg", "wav": "audio/wav", "flac": "audio/flac",
                      "pcm": "audio/pcm"}
#: OpenAI's own default format, carried where a request names none.
SPEECH_DEFAULT_FORMAT = "mp3"
#: OpenAI's built-in voices: a speech build has voices of its own, not these. Named, one is refused
#: — or, where the app allows drops, the build's default voice speaks and the answer says so.
OPENAI_VOICES = frozenset({"alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer",
                           "verse", "marin", "cedar"})
#: A voice an app registered (D253): named as OpenAI names a custom voice, `{"id": "voice_..."}`.
REGISTERED_VOICE = re.compile(r"^voice_[0-9a-f]{32}$")
#: A voice the request carries itself (D319): its sample as base64, the app's statement that the
#: speaker agreed and, optionally, what the sample says — a registration's fields less its name,
#: which nothing keeps; no other key, never beside an `id`. A statement left out is refused as a
#: registration's is (`consent_required`, by `voices.read_inline`), not as a shape.
CARRIED_VOICE_FIELDS = frozenset({"audio_sample", "consent", "transcript"})
#: Speech fields that need nothing carried when they say this.
_SPEECH_DEFAULTS = {"stream_format": ("audio",), "instructions": ("",)}
_SPEECH_HARMLESS = frozenset({"user"})
#: What a speech request asked with `"read_as": true` is answered as (D280): JSON, not audio.
READ_AS_OBJECT = "speech.read_as"
READ_AS_MEDIA_TYPE = "application/json"


def _speech_max_characters() -> int:
    """The longest text a speech build reads in one request: its task's own bound."""
    from . import pytorch_builds

    rule = pytorch_builds.tasks()["text-to-speech"]["speech"]["inputs"]["text"]
    return int(rule["max_length"])


class _Object(dict):
    """A JSON object as decoded, remembering whether it named a key more than once."""

    __slots__ = ("repeated",)


def _object(pairs: list[tuple[str, Any]]) -> _Object:
    found = _Object(pairs)
    found.repeated = len(found) != len(pairs)
    return found


def speech_voice(body: bytes) -> tuple[Optional[str], Optional[dict[str, Any]]]:
    """The voice a speech request names beyond a built-in one: a registered voice's id
    (`"voice": {"id": "voice_..."}`, D269), or the voice it carries itself (`"voice":
    {"audio_sample": "<base64>", "consent": true, "transcript": "..."}`, D319) as that object,
    its shape checked and nothing in it read further — `(id, None)`, `(None, carried)`, or
    `(None, None)` where it names a built-in voice or none. An object that is anything else — a key
    beside those, one named twice, an id and a sample together — is `ValueError`: a voice is a
    name, one id or one sample, and nothing in it is passed on unread."""
    asked = json.loads(body, object_pairs_hook=_object)
    voice = asked.get("voice") if isinstance(asked, dict) else None
    if not isinstance(voice, dict):
        return None, None
    if not getattr(voice, "repeated", False):
        if set(voice) == {"id"}:
            if isinstance(voice["id"], str) and REGISTERED_VOICE.fullmatch(voice["id"]):
                return voice["id"], None
        elif "audio_sample" in voice and set(voice) <= CARRIED_VOICE_FIELDS and isinstance(voice["audio_sample"], str):
            return None, dict(voice)
    raise ValueError('a voice object is a registered voice, `{"id": "voice_<32 hex>"}`, or a sample sent with the '
                     'request, `{"audio_sample": "<base64>", "consent": true}` with an optional `transcript` — '
                     "each key once, nothing beside them, and never both")


def speech_to_build_request(body: bytes, *, lenient: bool = False,
                            sample: Optional[dict[str, Any]] = None) -> tuple[bytes, list[str]]:
    """OpenAI's `{"model", "input", "voice", "response_format", "speed"}` as a speech build's
    `{"model", "inputs"}` (D269). A built-in voice by its name; a registered voice, or one the
    request carries (D319), by the sample the router opened or checked for it (`sample`:
    `voice_sample`, and `voice_sample_text` where its app gave a transcript) — never the request's
    own field passed on unread: the engine is given the bytes the router read. A stream of events
    is refused whatever the app allows: the speech comes whole. One of OpenAI's own voices, AAC,
    `instructions` and any other field are refused by name, or dropped where the app allows."""
    asked = json.loads(body)
    if not isinstance(asked, dict):
        raise ValueError("the body is not a JSON object")
    if asked.get("stream_format") not in (None, "audio"):
        raise Unsupported(["stream_format (speech made on the pool's machines comes whole)"])
    text = asked.get("input")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("`input` is the text to speak")
    most = _speech_max_characters()
    if len(text) > most:
        raise ValueError(f"`input` is at most {most} characters for a build on the pool's machines")
    missing = _Missing(lenient)
    inputs: dict[str, Any] = {"text": text}
    voice = asked.get("voice")
    if isinstance(voice, dict):
        if sample is None:
            raise ValueError("a voice object is spoken in only once the pool has opened it: a registered voice, or "
                             "the sample the request carries, checked")
        inputs.update(sample)
    elif isinstance(voice, str):
        if voice.lower() in OPENAI_VOICES:
            missing.add(f"voice {voice!r} (one of OpenAI's; a build here speaks in its own voices, or a registered one)")
        elif REGISTERED_VOICE.fullmatch(voice):
            raise ValueError('a registered voice is named `{"id": "' + voice + '"}`')
        else:
            inputs["voice"] = voice
    elif voice is not None:
        raise ValueError('`voice` is a voice\'s name, or `{"id": "voice_..."}`')
    kind = asked.get("response_format")
    if kind is None:
        inputs["format"] = SPEECH_DEFAULT_FORMAT
    elif isinstance(kind, str) and kind in SPEECH_MEDIA_TYPES:
        inputs["format"] = kind
    else:
        missing.add(f"response_format {kind!r} (a build here writes {', '.join(SPEECH_MEDIA_TYPES)}; "
                    f"dropped, it answers in {SPEECH_DEFAULT_FORMAT})")
        inputs["format"] = SPEECH_DEFAULT_FORMAT
    read_as = asked.get("read_as", False)
    if not isinstance(read_as, bool):
        raise ValueError("`read_as` is true or false")
    for key, value in asked.items():
        if key in ("model", "input", "voice", "response_format", "stream_format", "read_as") \
                or key in _SPEECH_HARMLESS:
            continue
        if key == "speed" and value is not None:
            inputs["speed"] = value  # its range is read with the request's facts, as OpenAI's is
        elif key == "seed" and isinstance(value, int) and not isinstance(value, bool):
            inputs["seed"] = value
        elif key in _SPEECH_DEFAULTS and value in _SPEECH_DEFAULTS[key]:
            continue
        elif key == "speed":
            continue
        else:
            missing.add(key)
    dropped = missing.done()
    return _dumps({"model": asked.get("model"), "inputs": inputs}), dropped


def build_to_speech_response(body: bytes) -> tuple[bytes, str]:
    """A speech build's answer as OpenAI's: the audio's own bytes, and their type."""
    answer = json.loads(body)
    outputs = answer.get("outputs") if isinstance(answer, dict) else None
    if not isinstance(outputs, dict) or not isinstance(outputs.get("audio"), str) \
            or outputs.get("format") not in SPEECH_MEDIA_TYPES:
        raise ValueError("the build's answer holds no speech")
    try:
        audio = base64.b64decode(outputs["audio"], validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("the build's speech is not base64") from None
    return audio, SPEECH_MEDIA_TYPES[outputs["format"]]


def read_as_answer(model: Any, text: str, read_as: str, hebrew: bool) -> bytes:
    """How a speech request's text is read aloud (D280): `input` as the app sent it, `read_as` the
    text the speech model reads, and whether the Hebrew step read it."""
    return _dumps({"object": READ_AS_OBJECT, "model": model, "input": text, "read_as": read_as, "hebrew": hebrew})


def read_as_written(body: bytes) -> bytes:
    """A request asked with `"read_as": true` for a model no build on the pool's own machines
    serves (D280): answered by the pool, with the text as written — a hosted API is given it so —
    and `hebrew` false, no host and no hosted API asked. Its text is held as a speech request's is;
    a stream of events is refused, as for speech; what else it carries is the hosted API's to
    judge, and none is asked."""
    asked = json.loads(body)
    if not isinstance(asked, dict):
        raise ValueError("the body is not a JSON object")
    if asked.get("stream_format") not in (None, "audio"):
        raise Unsupported(["stream_format (how a text is read aloud is answered whole)"])
    text = asked.get("input")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("`input` is the text to speak")
    return read_as_answer(asked.get("model"), text, text, False)


class SpeechTranslation:
    """One request on OpenAI's speech path carried to a speech build, and back (D269). The router
    opens a registered voice — or checks the sample the request carries (D319) — before the host is
    chosen and gives it here (`speaks_in`); the type of the answer is the format the build wrote. A
    request asked with `"read_as": true` (D280) is carried with the same inputs less the voice's
    sample — the text alone is read — and answered in JSON: how the build reads its text, not the
    speech."""

    source_path = SPEECH_PATH
    target_path = BUILD_SPEECH_PATH

    def __init__(self, *, lenient: bool) -> None:
        self.lenient = lenient
        self.dropped: list[str] = []
        self.include_usage = False
        self.media_type: Optional[str] = None
        #: The voice's sample and its transcript, as the router handed them over (`speaks_in`).
        self._voice: Optional[tuple[bytes, Optional[str]]] = None
        #: The request's own `model` and `input`, where it asks how its text is read (D280).
        self._read_as: Optional[tuple[Any, str]] = None

    def speaks_in(self, sample: bytes, transcript: Optional[str]) -> None:
        """The voice's sample: a registered voice's, as the router opened it with the request's key
        (D254), or the one the request carried, as the router decoded and checked it (D319). Kept
        as bytes until `request`, which the router runs off its loop: up to 16 MB to encode."""
        self._voice = (sample, transcript)

    def request(self, body: bytes) -> bytes:
        sample = None
        if self._voice is not None:
            sample = {"voice_sample": base64.b64encode(self._voice[0]).decode("ascii"),
                      **({"voice_sample_text": self._voice[1]} if self._voice[1] else {})}
        out, self.dropped = speech_to_build_request(body, lenient=self.lenient, sample=sample)
        carried = json.loads(out)
        asked = json.loads(body)
        if asked.get("read_as") is True:
            # Held to the same rules as speech, then sent without the voice's sample: only the text
            # is read, and the sample would be megabytes for nothing. Asked among the inputs, which
            # an engine's server before gpm-agent 0.46.0 refuses as one it does not know: never
            # taken for speech there.
            for key in ("voice_sample", "voice_sample_text"):
                carried["inputs"].pop(key, None)
            carried["inputs"]["read_as"] = True
            self._read_as = (asked.get("model"), asked["input"])
            self.media_type = READ_AS_MEDIA_TYPE
            return _dumps(carried)
        # Said before the answer comes: a whole answer read as a stream has its headers sent first.
        self.media_type = SPEECH_MEDIA_TYPES[carried["inputs"]["format"]]
        return out

    def response(self, body: bytes) -> bytes:
        if self._read_as is not None:
            answer = json.loads(body)
            outputs = answer.get("outputs") if isinstance(answer, dict) else None
            if not isinstance(outputs, dict) or not isinstance(outputs.get("read_as"), str) \
                    or not isinstance(outputs.get("hebrew"), bool):
                raise ValueError("the build's answer says nothing of how it reads the text")
            return read_as_answer(self._read_as[0], self._read_as[1], outputs["read_as"], outputs["hebrew"])
        audio, media_type = build_to_speech_response(body)
        if media_type != self.media_type:
            raise ValueError("the build wrote another format than the one asked for")
        return audio

    def stream(self) -> Any:
        return _Whole()  # never reached: a stream is refused as the request is translated

    def error(self, body: bytes) -> bytes:
        return error_into(SPEECH_PATH, body)


def speech_unsupported(body: bytes) -> list[str]:
    """What a speech request carries that a speech build cannot take, without translating it for a
    host. A registered voice is not among them: the router opens it."""
    try:
        return speech_to_build_request(body, lenient=True, sample={})[1]
    except Unsupported as refused:
        return refused.fields
    except ValueError as bad:
        # Said in its own words — a text past the build's bound — so the app knows what to change.
        return [str(bad)[:300]]
    except (TypeError, AttributeError):
        return ["the body"]


# ====================================================================================
# The pool's sound request -> a text-to-audio build's sound path (S29, D346)
# ====================================================================================

#: The pool's own sound path, and the path a pytorch sound build is asked on: its own, never
#: `/v1/predict`, which a sound build refuses (D347).
SOUND_PATH = "/v1/audio/generations"
BUILD_SOUND_PATH = "/v1/sound"
#: The formats a sound build encodes (its task's `format` input), each as the answer's type.
SOUND_MEDIA_TYPES = {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg", "opus": "audio/ogg"}
#: The format a sound is written in where its request names none.
SOUND_DEFAULT_FORMAT = "wav"
#: Fields a sound build takes under its own name, as the request names them: each held to its bounds
#: with the request's facts (`openai_api.sound_facts`).
_SOUND_CARRIED = {"seed": "seed", "negative_prompt": "negative_prompt", "steps": "steps", "guidance": "guidance"}
_SOUND_DEFAULTS = {"n": (1,), "stream": (False,)}
_SOUND_HARMLESS = frozenset({"user"})


def sound_to_build_request(body: bytes, *, lenient: bool = False, default_seconds: float = 10.0,
                           steps: Optional[int] = None) -> tuple[bytes, list[str]]:
    """The pool's `{"model", "prompt", "seconds", "response_format", ...}` as a sound build's
    `{"model", "inputs"}` (D346): its length always said — `default_seconds`, the pool's
    `sounds.default_seconds`, where the request names none — and its format (`wav` where it names
    none); `steps` is what the build's catalog entry makes it at, where the request names none
    (D327). A stream is refused whatever the app allows: a sound comes whole. Any field the build
    does not take is refused by name, or dropped where the app allows. The fields' bounds are held
    with the request's facts, before a host is chosen."""
    asked = json.loads(body)
    if not isinstance(asked, dict):
        raise ValueError("the body is not a JSON object")
    if asked.get("stream") is not None and asked.get("stream") is not False:
        raise Unsupported(["stream (a sound made on the pool's machines comes whole)"])
    prompt = asked.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("`prompt` is what to hear, in words")
    seconds = asked.get("seconds")
    inputs: dict[str, Any] = {"prompt": prompt,
                              "seconds": float(seconds if seconds is not None else default_seconds)}
    kind = asked.get("response_format")
    inputs["format"] = SOUND_DEFAULT_FORMAT if kind is None else kind
    if inputs["format"] not in SOUND_MEDIA_TYPES:
        raise ValueError(f"`response_format` is one of {', '.join(SOUND_MEDIA_TYPES)}")
    missing = _Missing(lenient)
    for key, value in asked.items():
        if key in ("model", "prompt", "seconds", "response_format", "stream") or key in _SOUND_HARMLESS:
            continue
        if value is None and (key in _SOUND_CARRIED or key in _SOUND_DEFAULTS):
            continue  # a field the pool reads, said as null: unsaid
        if key in _SOUND_CARRIED:
            inputs[_SOUND_CARRIED[key]] = value
        elif key in _SOUND_DEFAULTS and value in _SOUND_DEFAULTS[key]:
            continue
        else:
            missing.add(key)
    dropped = missing.done()
    if steps is not None and "steps" not in inputs:
        inputs["steps"] = steps
    return _dumps({"model": asked.get("model"), "inputs": inputs}), dropped


#: What a sound build's answer says of the sound it made, said to the app in headers (D346).
SOUND_SAID = (("audio_seconds", "X-GPM-Seconds"), ("sample_rate", "X-GPM-Sample-Rate"), ("channels", "X-GPM-Channels"))


def build_to_sound_response(body: bytes) -> tuple[bytes, str, dict[str, Any]]:
    """A sound build's answer as the pool's: the audio's own bytes, their type, and what the build
    says of the sound — its length, rate, channels and seed."""
    answer = json.loads(body)
    outputs = answer.get("outputs") if isinstance(answer, dict) else None
    if not isinstance(outputs, dict) or not isinstance(outputs.get("audio"), str) \
            or outputs.get("format") not in SOUND_MEDIA_TYPES:
        raise ValueError("the build's answer holds no sound")
    try:
        audio = base64.b64decode(outputs["audio"], validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("the build's sound is not base64") from None
    return audio, SOUND_MEDIA_TYPES[outputs["format"]], outputs


def _said_number(value: Any) -> Optional[str]:
    """A figure a build said, as a header's value: a plain number, never anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or abs(value) > 1e12:
        return None
    return str(value) if isinstance(value, int) else f"{value:g}"


class SoundTranslation:
    """One request on the pool's sound path carried to a sound build, and back (D346). The
    router sets the length a request naming none is made at (`default_seconds`) and the steps the
    build's catalog entry makes it at (`default_steps`, D327); the answer is the sound's own bytes,
    typed by the format asked, and what the build says of it is said in `headers`: its length, rate
    and channels — and its seed where the request named none, so a sound liked can be asked again."""

    source_path = SOUND_PATH
    target_path = BUILD_SOUND_PATH

    def __init__(self, *, lenient: bool) -> None:
        self.lenient = lenient
        self.dropped: list[str] = []
        self.include_usage = False
        self.media_type: Optional[str] = None
        self.default_seconds = 10.0
        self.default_steps: Optional[int] = None
        #: What the answer says of the sound made, as headers to the app; filled as it is read.
        self.headers: dict[str, str] = {}
        self._seeded = False

    def request(self, body: bytes) -> bytes:
        out, self.dropped = sound_to_build_request(body, lenient=self.lenient, default_seconds=self.default_seconds,
                                                   steps=self.default_steps)
        carried = json.loads(out)
        self._seeded = "seed" in carried["inputs"]
        # Said before the answer comes: a whole answer read as a stream has its headers sent first.
        self.media_type = SOUND_MEDIA_TYPES[carried["inputs"]["format"]]
        return out

    def response(self, body: bytes) -> bytes:
        audio, media_type, said = build_to_sound_response(body)
        if media_type != self.media_type:
            raise ValueError("the build wrote another format than the one asked for")
        for field, header in SOUND_SAID:
            value = _said_number(said.get(field))
            if value is not None:
                self.headers[header] = value
        seed = said.get("seed")
        if not self._seeded and isinstance(seed, int) and not isinstance(seed, bool) and 0 <= seed < 2**63:
            self.headers["X-GPM-Seed"] = str(seed)
        return audio

    def stream(self) -> Any:
        return _Whole()  # never reached: a stream is refused as the request is translated

    def error(self, body: bytes) -> bytes:
        return error_into(SOUND_PATH, body)


def sound_unsupported(body: bytes) -> list[str]:
    """What a sound request carries that a sound build cannot take, without translating it for a
    host."""
    try:
        return sound_to_build_request(body, lenient=True)[1]
    except Unsupported as refused:
        return refused.fields
    except ValueError as bad:
        return [str(bad)[:300]]
    except (TypeError, AttributeError):
        return ["the body"]


# ====================================================================================
# The pool's enhancement form -> an enhance-audio build's path (S29 (c), D358)
# ====================================================================================

#: The pool's own enhancement path, and the path a pytorch enhancement build is asked on: its own,
#: never `/v1/predict`, which an enhancement build refuses (D359).
ENHANCE_PATH = "/v1/audio/enhancements"
BUILD_ENHANCE_PATH = "/v1/enhance"
#: The format a cleaned recording is written in where its form names none.
ENHANCE_DEFAULT_FORMAT = "wav"
#: What an enhancement build's answer says of the recording it cleaned, said to the app in headers.
ENHANCE_SAID = (("audio_seconds", "X-GPM-Seconds"), ("sample_rate", "X-GPM-Sample-Rate"),
                ("channels", "X-GPM-Channels"))


def enhance_to_build_request(content_type: str, body: bytes) -> bytes:
    """The pool's form — `file`, `model`, `response_format` — as an enhancement build's
    `{"model", "inputs": {"audio", "format"}}` (D358): the recording's own bytes, untouched,
    as base64, and its format (`wav` where it names none). Its fields were held as the request was
    read (`openai_api.enhance_facts`); this reads the same form again, as strictly."""
    from .engines import multipart, openai_api

    parts = multipart.parse(content_type, body, max_parts=len(openai_api.ENHANCE_FIELDS))
    recording = next((part for part in parts if part.name == "file" and part.filename is not None), None)
    if recording is None or any(part.name not in openai_api.ENHANCE_FIELDS for part in parts):
        raise ValueError("the form is not an enhancement's: file, model and response_format")
    kind = multipart.field(parts, "response_format") or ENHANCE_DEFAULT_FORMAT
    if kind not in SOUND_MEDIA_TYPES:
        raise ValueError(f"`response_format` is one of {', '.join(SOUND_MEDIA_TYPES)}")
    return _dumps({"model": multipart.field(parts, "model"),
                   "inputs": {"audio": base64.b64encode(recording.data).decode("ascii"), "format": kind}})


class EnhanceTranslation(SoundTranslation):
    """One request on the pool's enhancement path carried to an enhancement build, and back
    (D358). The router sets the form's own `content_type` before the request is carried;
    the answer is the cleaned recording's own bytes, typed by the format asked, and what the build
    says of it — its length, rate and channels (always one) — is said in `headers`."""

    source_path = ENHANCE_PATH
    target_path = BUILD_ENHANCE_PATH

    def __init__(self, *, lenient: bool) -> None:
        super().__init__(lenient=lenient)
        #: The form's own Content-Type, its boundary in it: set by the router.
        self.content_type: Optional[str] = None
        self._seeded = True  # a cleaned recording is drawn from no seed: none is said

    def request(self, body: bytes) -> bytes:
        if not self.content_type:
            raise ValueError("an enhancement's form is carried with its own Content-Type")
        out = enhance_to_build_request(self.content_type, body)
        self.media_type = SOUND_MEDIA_TYPES[json.loads(out)["inputs"]["format"]]
        return out

    def response(self, body: bytes) -> bytes:
        audio, media_type, said = build_to_sound_response(body)
        if media_type != self.media_type:
            raise ValueError("the build wrote another format than the one asked for")
        if said.get("channels") != 1:
            raise ValueError("the build's cleaned recording is not one channel")
        for field, header in ENHANCE_SAID:
            value = _said_number(said.get(field))
            if value is not None:
                self.headers[header] = value
        if said.get("watermarked") is True:
            # A network that re-synthesises the voice marks its every answer (D266): said, so an app can tell.
            self.headers["X-GPM-Watermarked"] = "true"
        return audio

    def error(self, body: bytes) -> bytes:
        return error_into(ENHANCE_PATH, body)


# ====================================================================================
# The pool's cutout form -> an image-matting build's path (D386)
# ====================================================================================

#: The pool's own cutout path, and the path a pytorch cutout build is asked on: its own, never
#: `/v1/predict`, which a cutout build refuses.
CUTOUT_PATH = "/v1/images/cutout"
BUILD_CUTOUT_PATH = "/v1/cutout"
#: What a cutout answers where its form names nothing: the picture with its mask as the alpha.
CUTOUT_DEFAULT_OUTPUT = "rgba"
#: What a cutout build's answer says of the picture, said to the app in headers.
CUTOUT_SAID = (("width", "X-GPM-Width"), ("height", "X-GPM-Height"))


def cutout_to_build_request(content_type: str, body: bytes) -> bytes:
    """The pool's form — `image`, `model`, `output` — as a cutout build's
    `{"model", "inputs": {"image", "output"}}` (D386): the picture's own bytes, untouched, as
    base64, and what is answered (`rgba` where it names nothing). Its fields were held as the request
    was read (`openai_api.cutout_facts`); this reads the same form again, as strictly."""
    from .engines import multipart, openai_api

    parts = multipart.parse(content_type, body, max_parts=len(openai_api.CUTOUT_FIELDS))
    picture = next((part for part in parts if part.name == "image" and part.filename is not None), None)
    if picture is None or any(part.name not in openai_api.CUTOUT_FIELDS for part in parts):
        raise ValueError("the form is not a cutout's: image, model and output")
    output = multipart.field(parts, "output") or CUTOUT_DEFAULT_OUTPUT
    if output not in openai_api.CUTOUT_OUTPUTS:
        raise ValueError(f"`output` is one of {', '.join(openai_api.CUTOUT_OUTPUTS)}")
    return _dumps({"model": multipart.field(parts, "model"),
                   "inputs": {"image": base64.b64encode(picture.data).decode("ascii"), "output": output}})


class CutoutTranslation:
    """One request on the pool's cutout path carried to a cutout build, and back (D386). The
    router sets the form's own `content_type` before the request is carried; the answer is the PNG's
    own bytes, and what the build says of it — the picture's width and height — is said in
    `headers`."""

    source_path = CUTOUT_PATH
    target_path = BUILD_CUTOUT_PATH

    def __init__(self, *, lenient: bool) -> None:
        self.lenient = lenient
        self.dropped: list[str] = []
        self.include_usage = False
        self.media_type: Optional[str] = "image/png"
        #: The form's own Content-Type, its boundary in it: set by the router.
        self.content_type: Optional[str] = None
        #: What the answer says of the picture, as headers to the app; filled as it is read.
        self.headers: dict[str, str] = {}
        self._output: Optional[str] = None

    def request(self, body: bytes) -> bytes:
        if not self.content_type:
            raise ValueError("a cutout's form is carried with its own Content-Type")
        out = cutout_to_build_request(self.content_type, body)
        self._output = json.loads(out)["inputs"]["output"]
        return out

    def response(self, body: bytes) -> bytes:
        answer = json.loads(body)
        outputs = answer.get("outputs") if isinstance(answer, dict) else None
        if not isinstance(outputs, dict) or not isinstance(outputs.get("image"), str) or outputs.get("format") != "png":
            raise ValueError("the build's answer holds no PNG")
        if outputs.get("output") != self._output:
            raise ValueError("the build answered another output than the one asked for")
        try:
            picture = base64.b64decode(outputs["image"], validate=True)
        except (binascii.Error, ValueError):
            raise ValueError("the build's picture is not base64") from None
        if not picture.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("the build's picture is not a PNG")
        for field, header in CUTOUT_SAID:
            value = _said_number(outputs.get(field))
            if value is not None:
                self.headers[header] = value
        return picture

    def stream(self) -> Any:
        return _Whole()  # never reached: a cutout's form takes no `stream`

    def error(self, body: bytes) -> bytes:
        return error_into(CUTOUT_PATH, body)


# ====================================================================================
# Errors, in the app's format
# ====================================================================================


def _openai_error_of(error: dict[str, Any]) -> dict[str, Any]:
    return {"message": error.get("message", ""), "type": error.get("type", "api_error"), "code": error.get("type")}


def _anthropic_error_of(error: dict[str, Any]) -> dict[str, Any]:
    return {"type": error.get("type") or error.get("code") or "api_error", "message": error.get("message", "")}


def error_into(source_path: str, body: bytes) -> bytes:
    """A provider's error answer, in the format the app asked in."""
    try:
        parsed = json.loads(body)
    except ValueError:
        return body
    if not isinstance(parsed, dict):
        return body
    error = parsed.get("error") if isinstance(parsed.get("error"), dict) else {"message": str(parsed)}
    if source_path == CHAT_PATH or source_path in PICTURE_PATHS or source_path in (SPEECH_PATH, SOUND_PATH,
                                                                                    ENHANCE_PATH, CUTOUT_PATH):
        return _dumps({"error": _openai_error_of(error)})
    return _dumps({"type": "error", "error": _anthropic_error_of(error)})


# ====================================================================================
# One request's translation, as the router uses it
# ====================================================================================


class Translation:
    """How one request is carried to a host that does not speak its format, and back."""

    def __init__(self, source_path: str, *, lenient: bool, default_max_tokens: int = DEFAULT_MAX_TOKENS):
        self.source_path = source_path
        self.target_path = peer(source_path) or source_path
        self.lenient = lenient
        self.default_max_tokens = default_max_tokens
        self.dropped: list[str] = []
        self.include_usage = False
        #: A picture's: the steps its build's catalog entry draws at, set by the router for the build
        #: chosen (D327) — asked where the request names none.
        self.default_steps: Optional[int] = None

    def request(self, body: bytes) -> bytes:
        if self.source_path in PICTURE_PATHS:
            out, self.dropped = images_to_predict_request(body, lenient=self.lenient,
                                                          edit=self.source_path == EDIT_PATH,
                                                          steps=self.default_steps)
            return out
        if self.source_path == CHAT_PATH:
            asked = json.loads(body)
            options = asked.get("stream_options")
            self.include_usage = isinstance(options, dict) and options.get("include_usage") is True
            out, self.dropped = openai_to_anthropic_request(body, lenient=self.lenient,
                                                            default_max_tokens=self.default_max_tokens)
            return out
        out, self.dropped = anthropic_to_openai_request(body, lenient=self.lenient)
        return out

    def response(self, body: bytes) -> bytes:
        if self.source_path in PICTURE_PATHS:
            return predict_to_images_response(body)
        if self.source_path == CHAT_PATH:
            return anthropic_to_openai_response(body)
        return openai_to_anthropic_response(body)

    def stream(self) -> Any:
        if self.source_path == CHAT_PATH:
            return AnthropicToOpenAIStream(self.include_usage)
        return OpenAIToAnthropicStream()

    def error(self, body: bytes) -> bytes:
        return error_into(self.source_path, body)


def unsupported(source_path: str, body: bytes) -> list[str]:
    """What this request carries that its translation could not, without translating it for a
    host — so the pool knows before choosing one whether a translating host may take it."""
    try:
        if source_path in PICTURE_PATHS:
            return images_to_predict_request(body, lenient=True, edit=source_path == EDIT_PATH)[1]
        if source_path == CHAT_PATH:
            return openai_to_anthropic_request(body, lenient=True)[1]
        return anthropic_to_openai_request(body, lenient=True)[1]
    except Unsupported as refused:
        return refused.fields
    except (ValueError, TypeError, AttributeError):
        return ["the body"]
