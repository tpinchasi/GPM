"""The tools (docs/spec/mcp-server.md §3): each a call of the client SDK, its answer as content and
facts, the pool's refusal as a tool error. The server holds no state between calls but the files
it writes."""

from __future__ import annotations

import asyncio
import base64
import contextvars
import io
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated, Any, AsyncIterator, Awaitable, Callable, Optional

from gpm_client import AsyncPoolClient, PoolError, RetryPolicy, image_part
from mcp.server.mcpserver import Context, MCPServer
from mcp.types import (
    CallToolResult,
    ContentBlock,
    ImageContent,
    ResourceLink,
    TextContent,
    ToolAnnotations,
)
from pydantic import Field

from . import __version__
from .files import PICTURES, RECORDINGS, Files, Refused, picture_kind
from .results import answer, from_error, scrub
from .settings import MODEL_SETTINGS, Settings

log = logging.getLogger("gpm_mcp")

#: The call being served, for the SDK's word that it is waiting for capacity: its waits are sent to
#: that call's client as progress.
_WAITING: contextvars.ContextVar[Optional["_Progress"]] = contextvars.ContextVar("gpm_mcp_waiting", default=None)

#: A model's name, as an argument: bounded, and with no control character, so that the log line it
#: is written in stays one line.
MODEL_NAME = {"max_length": 200, "pattern": r"^[^\x00-\x1f\x7f]*$"}

#: Hints only: the client's own permission prompts are what put a person in the loop.
READS = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
MAY_SPEND = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=True)

INSTRUCTIONS = """\
Tools for a GPM pool: models served on the operator's machines, rented machines or hosted APIs, \
behind one address. list_models names the models; every other tool takes a model's name (or uses \
the default the person set). A model sent to a tool whose kind it does not serve is refused \
(kind_not_served): try another. Pictures and recordings are named by their path on the machine \
this server runs on, inside the folders the person named; pictures drawn are written to the \
output folder, and the path is returned."""


class _Progress:
    """Progress for one call: each wait for capacity, its reason as the message. Progress is the
    seconds since the call began, out of `GPM_MCP_MAX_WAIT_S`, so it only grows."""

    def __init__(self, ctx: Context, total: float, key: str):
        self._ctx, self._total, self._key = ctx, total, key
        self._started = time.monotonic()
        self._last = 0.0
        self._sending: set[asyncio.Task] = set()

    def waiting(self, reason: str, next_s: float) -> None:
        self._last = round(max(time.monotonic() - self._started, self._last + 0.001), 3)
        message = scrub(f"waiting for the pool: {reason}; trying again in {next_s:.1f} s", self._key)
        task = asyncio.get_running_loop().create_task(self._send(self._last, message))
        self._sending.add(task)
        task.add_done_callback(self._sending.discard)

    async def _send(self, progress: float, message: str) -> None:
        try:
            # The total only while progress is within it: one call may wait twice (a status look first).
            total = self._total if self._total and progress <= self._total else None
            await self._ctx.report_progress(progress, total, message)
        except Exception:  # noqa: BLE001 - a progress note that cannot be sent never fails the call
            pass

    async def drain(self) -> None:
        if self._sending:
            await asyncio.gather(*self._sending, return_exceptions=True)


def _on_wait(reason: str, waited_s: float, next_s: float) -> None:
    progress = _WAITING.get()
    if progress is not None:
        progress.waiting(reason, next_s)


def build_server(settings: Settings, *, backoff_initial_s: float = 2.0, backoff_max_s: float = 60.0) -> MCPServer:
    """The server for `settings`. The pool's client is made when the server starts serving its client
    and closed when it stops; `backoff_*` are the SDK's waits between tries (shorter in tests)."""
    files = Files(settings)
    policy = RetryPolicy(max_wait_s=settings.max_wait_s, backoff_initial_s=backoff_initial_s,
                         backoff_max_s=backoff_max_s, on_wait=_on_wait)

    @asynccontextmanager
    async def connection(app: MCPServer) -> AsyncIterator[AsyncPoolClient]:
        pool = AsyncPoolClient(base_url=settings.url, api_key=settings.key, retry_policy=policy)
        try:
            yield pool
        finally:
            await pool.aclose()

    server = MCPServer("gpm-mcp", version=__version__, instructions=INSTRUCTIONS, lifespan=connection,
                       log_level="WARNING")

    def pool_of(ctx: Context) -> AsyncPoolClient:
        return ctx.request_context.lifespan_context

    def model_for(tool: str, given: Optional[str]) -> str:
        model = (given or "").strip() or settings.models.get(tool)
        if not model:
            raise Refused("no_model", f"no model was named, and the person set no default ({MODEL_SETTINGS[tool]})",
                          "Nothing was sent to the pool. Call list_models, and name one of its models.")
        return model

    async def run(tool: str, ctx: Context, model: Optional[str],
                  work: Callable[[], Awaitable[CallToolResult]]) -> CallToolResult:
        """One call: its waits sent as progress, any failure as a tool error, one line in the log —
        the tool, the model, the outcome's reason and the seconds; never a key, prompt or file."""
        started = time.monotonic()
        progress = _Progress(ctx, settings.max_wait_s, settings.key)
        token = _WAITING.set(progress)
        failed = ""
        try:
            result = await work()
        except Exception as exc:  # noqa: BLE001 - every failure is the model's to read, as a tool error
            result = from_error(exc, url=settings.url, max_wait_s=settings.max_wait_s, keep_on=settings.keep_on)
            if not isinstance(exc, (PoolError, Refused)):
                failed = f" ({type(exc).__name__})"
        finally:
            _WAITING.reset(token)
            await progress.drain()
        outcome = result.structured_content.get("reason", "refused") if result.is_error else "ok"
        log.info(scrub(f"{tool} model={model or '-'} outcome={outcome}{failed} {time.monotonic() - started:.1f}s",
                       settings.key))
        return _scrubbed(result, settings.key)

    # --- list_models ---

    @server.tool(annotations=READS, structured_output=False)
    async def list_models(ctx: Context) -> CallToolResult:
        """The models the pool serves, and whether any machine is ready. Every other tool takes one of
        these names as `model`. Not every model does every thing: one sent to a tool whose kind it
        does not serve is refused (kind_not_served), and another can be tried."""

        async def work() -> CallToolResult:
            status = await pool_of(ctx).status()
            models = [m for m in status.get("model_set") or [] if isinstance(m, str)]
            capacity = status.get("capacity") if isinstance(status.get("capacity"), dict) else {}
            supervisor = status.get("supervisor") if isinstance(status.get("supervisor"), dict) else {}
            defaults = {tool: settings.models.get(tool) for tool in MODEL_SETTINGS}
            lines = [f"The pool serves {len(models)} model(s): " + (", ".join(models) or "none") + ".",
                     f"Machines ready: {capacity.get('hosts_ready', 'unknown')}"
                     f" (workers busy {capacity.get('workers_busy', '?')} of {capacity.get('workers_total', '?')});"
                     f" a hosted API may answer besides them.",
                     "Defaults here: " + ", ".join(f"{tool} → {name or 'none (name a model)'}"
                                                   for tool, name in defaults.items()) + "."]
            if supervisor.get("running") is False:
                lines.append("The pool's supervisor is not running: nothing is rented or recovered until it is back.")
            facts = {"models": models, "hosts_ready": capacity.get("hosts_ready"),
                     "workers_total": capacity.get("workers_total"), "workers_busy": capacity.get("workers_busy"),
                     "supervisor_running": supervisor.get("running"), "defaults": defaults,
                     "contract_version": status.get("contract_version")}
            return answer("\n".join(lines), facts)

        return await run("list_models", ctx, None, work)

    # --- ask ---

    @server.tool(annotations=MAY_SPEND, structured_output=False)
    async def ask(
        ctx: Context,
        prompt: Annotated[str, Field(description="The question or instruction, as the model is to read it.",
                                     min_length=1)],
        model: Annotated[Optional[str], Field(description="A model from list_models; the person's default "
                                                          "where left out.", **MODEL_NAME)] = None,
        pictures: Annotated[Optional[list[str]], Field(
            description="Pictures for the model to look at: each a path on this machine, inside the folders "
                        "the person named (or the output folder), or a small data: address. PNG, JPEG or WebP.",
            max_length=8)] = None,
        system: Annotated[Optional[str], Field(description="A system message, where wanted.")] = None,
        max_tokens: Annotated[Optional[int], Field(description="The most the answer may run to, in tokens.",
                                                   ge=1)] = None,
        temperature: Annotated[Optional[float], Field(ge=0, le=2)] = None,
    ) -> CallToolResult:
        """A question to a model the pool serves, with pictures where given; answers with the model's
        words. The pool may send the request to a hosted API or a rented machine, as it may any
        app's, unless the person keeps it on the operator's own machines (GPM_MCP_KEEP_ON)."""
        chosen = (model or "").strip() or settings.models.get("ask")

        async def work() -> CallToolResult:
            name = model_for("ask", model)
            content: Any = prompt
            if pictures:
                parts: list[dict] = [{"type": "text", "text": prompt}]
                for given in pictures:
                    data, kind = files.picture(given)
                    parts.append(image_part(data, mime=kind))
                content = parts
            messages = ([{"role": "system", "content": system}] if system else []) + \
                [{"role": "user", "content": content}]
            options = {k: v for k, v in (("max_tokens", max_tokens), ("temperature", temperature)) if v is not None}
            reply = await pool_of(ctx).chat(name, messages, keep_on=settings.keep_on, **options)
            facts = {"answer": reply.content, "model": reply.served_model, "wait_s": reply.wait_s,
                     "cost_usd": reply.cost_usd}
            return answer(reply.content, facts)

        return await run("ask", ctx, chosen, work)

    # --- draw_picture ---

    @server.tool(annotations=MAY_SPEND, structured_output=False)
    async def draw_picture(
        ctx: Context,
        prompt: Annotated[str, Field(description="What to draw, or what to change in the pictures given.",
                                     min_length=1)],
        model: Annotated[Optional[str], Field(description="A model from list_models that draws; the person's "
                                                          "default where left out.", **MODEL_NAME)] = None,
        pictures: Annotated[Optional[list[str]], Field(
            description="One to four pictures to edit, each a path on this machine (inside the folders the "
                        "person named, or the output folder) or a small data: address. Left out: a new picture.",
            min_length=1, max_length=4)] = None,
        mask: Annotated[Optional[str], Field(description="With pictures: a mask picture (PNG) saying where to "
                                                         "change, where the model takes one.")] = None,
        size: Annotated[Optional[str], Field(description="WIDTHxHEIGHT, as 1024x1024, where the model takes it.",
                                             pattern=r"^(auto|\d{2,5}x\d{2,5})$")] = None,
        n: Annotated[int, Field(description="How many pictures (the pool's own machines draw one at a time).",
                                ge=1, le=4)] = 1,
        seed: Annotated[Optional[int], Field(description="The same seed draws the same picture again, where the "
                                                         "model draws from one.")] = None,
        steps: Annotated[Optional[int], Field(description="Steps to draw in, for the pool's own picture models.",
                                              ge=1, le=200)] = None,
        negative_prompt: Annotated[Optional[str], Field(description="What not to draw, where the model takes it."
                                                        )] = None,
        quality: Annotated[Optional[str], Field(description="A hosted picture model's quality (low, medium, "
                                                            "high, auto).")] = None,
    ) -> CallToolResult:
        """A picture drawn from words, or — given one to four pictures — an edit of them. Each picture
        is written to the output folder and its path returned; a small one is also shown inline,
        so it can be looked at. What a hosted API charged is said (cost_usd)."""
        chosen = (model or "").strip() or settings.models.get("draw_picture")

        async def work() -> CallToolResult:
            name = model_for("draw_picture", model)
            extra = {k: v for k, v in (("seed", seed), ("steps", steps), ("negative_prompt", negative_prompt),
                                       ("quality", quality)) if v is not None}
            pool = pool_of(ctx)
            if pictures:
                images = [files.picture(given)[0] for given in pictures]
                mask_bytes = files.picture(mask, "mask")[0] if mask else None
                made = await pool.edit_image(name, prompt, images, mask=mask_bytes, n=n, size=size,
                                             keep_on=settings.keep_on, **extra)
            else:
                if mask:
                    raise Refused("mask_without_pictures", "a mask was given with no pictures to edit",
                                  "Nothing was sent to the pool. Give the pictures the mask is for, or leave it out.")
                made = await pool.images(name, prompt, n=n, size=size, keep_on=settings.keep_on, **extra)
            return _pictures_answer(made, files, settings)

        return await run("draw_picture", ctx, chosen, work)

    # --- transcribe ---

    @server.tool(annotations=MAY_SPEND, structured_output=False)
    async def transcribe(
        ctx: Context,
        recording: Annotated[str, Field(description="The recording's path on this machine, inside the folders the "
                                                    "person named: WAV, FLAC, MP3, Ogg, WebM or M4A.",
                                        min_length=1)],
        model: Annotated[Optional[str], Field(description="A model from list_models that transcribes; the "
                                                          "person's default where left out.", **MODEL_NAME)] = None,
        language: Annotated[Optional[str], Field(description="The language spoken, as a code (en, he, …), where "
                                                             "known.", max_length=16)] = None,
        prompt: Annotated[Optional[str], Field(description="Words the recording uses — names, terms — to spell "
                                                           "them right.")] = None,
    ) -> CallToolResult:
        """A recording turned into text. The recording is read here and sent to the pool; only its
        transcript is returned."""
        chosen = (model or "").strip() or settings.models.get("transcribe")

        async def work() -> CallToolResult:
            name = model_for("transcribe", model)
            data, kind = files.recording(recording)
            upload = io.BytesIO(data)
            upload.name = "recording" + RECORDINGS[kind]  # its kind, never the person's file name
            heard = await pool_of(ctx).transcribe(name, upload, language=language, prompt=prompt,
                                                  keep_on=settings.keep_on)
            facts = {"text": heard.text, "language": heard.language, "model": heard.served_model,
                     "wait_s": heard.wait_s, "cost_usd": heard.cost_usd}
            return answer(heard.text, facts)

        return await run("transcribe", ctx, chosen, work)

    return server


def _pictures_answer(made: Any, files: Files, settings: Settings) -> CallToolResult:
    """Each picture written to a new file; shown inline too where its file is at most
    `GPM_MCP_INLINE_PICTURE_KB`."""
    shown: list[ContentBlock] = []
    lines: list[str] = []
    paths: list[str] = []
    inline: list[bool] = []
    for data in made.pictures:
        kind = picture_kind(data)
        path = files.write("picture", data, PICTURES.get(kind or "", ".bin"))
        paths.append(str(path))
        link = ResourceLink(type="resource_link", uri=path.as_uri(), name=path.name,
                            mime_type=kind or "application/octet-stream", size=len(data))
        if kind is not None and 0 < len(data) <= settings.inline_picture_bytes:
            shown.append(ImageContent(type="image", data=base64.b64encode(data).decode("ascii"), mime_type=kind))
            inline.append(True)
            lines.append(f"Written to {path} (shown inline).")
        else:
            inline.append(False)
            why = ("inline pictures are off" if settings.inline_picture_bytes == 0 else
                   "not a picture type that can be shown" if kind is None else
                   f"{len(data) / 1024:.0f} KB, over GPM_MCP_INLINE_PICTURE_KB")
            lines.append(f"Written to {path} (not shown inline: {why}).")
        shown.append(link)
    if not made.pictures:
        lines.append("The model answered with no picture.")
    if made.links_left:
        lines.append(f"Some pictures came only as links the pool could not fetch: {made.links_left}")
    facts = {"files": paths, "inline": inline, "model": made.served_model, "wait_s": made.wait_s,
             "cost_usd": made.cost_usd, "links_left": made.links_left}
    head = f"Drew {len(made.pictures)} picture(s) with {made.served_model}."
    return answer("\n".join([head, *lines]), facts, shown)


def _scrubbed(result: CallToolResult, key: str) -> CallToolResult:
    """The result with the key taken out of every text in it (it never should be in one)."""
    content: list[ContentBlock] = []
    for block in result.content:
        if isinstance(block, TextContent):
            block = block.model_copy(update={"text": scrub(block.text, key)})
        elif isinstance(block, ResourceLink):
            block = block.model_copy(update={"uri": scrub(block.uri, key), "name": scrub(block.name, key)})
        content.append(block)
    return result.model_copy(update={"content": content,
                                     "structured_content": scrub(result.structured_content, key)})
