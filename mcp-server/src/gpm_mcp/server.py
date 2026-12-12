"""The tools (docs/spec/mcp-server.md §3): each a call of the client SDK, its answer as content and
facts, the pool's refusal as a tool error. The server holds no state between calls but the files
it writes, and what the pool said of its models when the server started.

The agent's model sees capabilities, never a model's name (D352): each tool runs on
the pool's best model for its operation and the request's language (D350,
D351), within the key's models, and a tool whose operation has no best model is not
offered.
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import io
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated, Any, AsyncIterator, Awaitable, Callable, Optional

from gpm_client import AsyncPoolClient, PoolError, PoolRequestError, RetryPolicy, image_part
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
from .capabilities import OPERATIONS, PoolView, language_named, language_of
from .files import PICTURES, RECORDINGS, Files, Refused, picture_kind
from .results import answer, from_error, refusal, scrub
from .settings import Settings

log = logging.getLogger("gpm_mcp")

#: The call being served, for the SDK's word that it is waiting for capacity: its waits are sent to
#: that call's client as progress.
_WAITING: contextvars.ContextVar[Optional["_Progress"]] = contextvars.ContextVar("gpm_mcp_waiting", default=None)

#: The longest the server waits for the pool to say what it serves: when it starts, and when asked.
START_WAIT_S = 15.0

#: A language, as a tool takes one: an ISO 639-1 code.
LANGUAGE = {"pattern": r"^[a-z]{2}$",
            "description": "The language the request is written in, as an ISO 639-1 code (en, he, ar, …). Pass "
                           "it whenever you know it: the pool may keep a model of its own for that language. Left "
                           "out, it is read from the text's script where that says it, else the pool's default "
                           "is used."}

#: The pool's refusals that are about the model the server chose: said as the capability.
_ABOUT_THE_MODEL = frozenset({"model_not_in_pool", "model_not_in_workload", "kind_not_served"})

#: Hints only: the client's own permission prompts are what put a person in the loop.
READS = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
MAY_SPEND = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=True)

INSTRUCTIONS = """\
Tools for a GPM pool: models served on the operator's machines, rented machines or hosted APIs, \
behind one address. list_capabilities says what can be done here, in which languages, and whether \
it is ready; each other tool does one thing, on the model the pool's operator chose for it. Pass \
`language` when you know the language of the request. Pictures and recordings are named by their \
path on the machine this server runs on, inside the folders the person named; pictures drawn are \
written to the output folder, and the path is returned."""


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


class _Started:
    """What the pool said when the server started serving its client: the view its tools were
    offered from, or why it said nothing."""

    def __init__(self) -> None:
        self.view: Optional[PoolView] = None
        self.problem: Optional[str] = None
        self.offered: frozenset[str] = frozenset()


def build_server(settings: Settings, *, backoff_initial_s: float = 2.0, backoff_max_s: float = 60.0) -> MCPServer:
    """The server for `settings`. When it starts serving its client it makes the pool's client,
    reads what the pool serves for this key, and offers the tools that fit; `backoff_*` are the
    SDK's waits between tries (shorter in tests)."""
    files = Files(settings)
    policy = RetryPolicy(max_wait_s=settings.max_wait_s, backoff_initial_s=backoff_initial_s,
                         backoff_max_s=backoff_max_s, on_wait=_on_wait)
    started = _Started()

    async def first_look() -> None:
        """The pool's word on this key's models, read once, bounded: the tools are offered from it."""
        bound = min(settings.max_wait_s, START_WAIT_S)
        looking = AsyncPoolClient(base_url=settings.url, api_key=settings.key, retry_policy=RetryPolicy(
            max_wait_s=bound, backoff_initial_s=backoff_initial_s, backoff_max_s=backoff_max_s))
        started.view, started.problem = None, None
        try:
            # The retries stop at `bound`; a pool that takes the request and never answers, here.
            started.view = PoolView(await asyncio.wait_for(looking.status(), bound))
        except Exception as exc:  # noqa: BLE001 - said by list_capabilities, never a failed start
            if isinstance(exc, TimeoutError):
                started.problem = f"the pool at {settings.url} did not answer within {bound:g} s"
            else:
                said = from_error(exc, url=settings.url, max_wait_s=bound, keep_on=settings.keep_on)
                started.problem = said.structured_content.get("detail") or "no answer"
            started.problem = scrub(started.problem, settings.key)
            log.warning(scrub(f"the pool said nothing of what it serves at start: {started.problem}", settings.key))
        finally:
            await looking.aclose()

    @asynccontextmanager
    async def connection(app: MCPServer) -> AsyncIterator[AsyncPoolClient]:
        pool = AsyncPoolClient(base_url=settings.url, api_key=settings.key, retry_policy=policy)
        try:
            await first_look()
            offer(app)
            yield pool
        finally:
            await pool.aclose()

    server = MCPServer("gpm-mcp", version=__version__, instructions=INSTRUCTIONS, lifespan=connection,
                       log_level="WARNING")

    def pool_of(ctx: Context) -> AsyncPoolClient:
        return ctx.request_context.lifespan_context

    def view() -> PoolView:
        if started.view is None:  # never offered then; a call cannot get here
            raise Refused("pool_said_nothing", "the pool did not say what it serves when this server started",
                          "Nothing was sent. Tell the person to restart this server once the pool answers.")
        return started.view

    async def view_now(ctx: Context) -> PoolView:
        """The pool's word as the call is made: of an operator's ordered list, the model ready now is
        the answer (DPH-BEST), so it is read again, bounded as the start's look; where the pool does
        not answer in time, the last word stands and the call goes on. (With `GPM_MCP_MAX_WAIT_S=0`
        the start's look gets no answer either, so no tool that calls this is offered.) Every name
        said since the start stays among those kept out of what the server says: a model taken out
        of the key's set may still be quoted in a refusal."""
        current = view()
        try:
            status = await asyncio.wait_for(pool_of(ctx).status(), min(settings.max_wait_s, START_WAIT_S))
        except Exception:  # noqa: BLE001 - the call itself says what is wrong, if anything is
            return current
        fresh = PoolView(status)
        if fresh.says_models:
            fresh.names = fresh.names | current.names
            started.view = fresh
        return view()

    async def run(tool: str, ctx: Context, language: Optional[str],
                  work: Callable[[], Awaitable[CallToolResult]]) -> CallToolResult:
        """One call: its waits sent as progress, any failure as a tool error, one line in the log —
        the tool, the language, the outcome's reason and the seconds; never a key, prompt, file or
        model's name."""
        began = time.monotonic()
        progress = _Progress(ctx, settings.max_wait_s, settings.key)
        token = _WAITING.set(progress)
        failed = ""
        try:
            result = await work()
        except Exception as exc:  # noqa: BLE001 - every failure is the model's to read, as a tool error
            result = from_error(exc, url=settings.url, max_wait_s=settings.max_wait_s, keep_on=settings.keep_on)
            if not isinstance(exc, (PoolError, Refused)):
                failed = f" ({type(exc).__name__})"
            result = _as_the_capability(result, tool, language, exc)
        finally:
            _WAITING.reset(token)
            await progress.drain()
        outcome = result.structured_content.get("reason", "refused") if result.is_error else "ok"
        log.info(scrub(f"{tool} language={language or '-'} outcome={outcome}{failed} "
                       f"{time.monotonic() - began:.1f}s", settings.key))
        result = _scrubbed(result, settings.key)
        # A refusal may quote the model the pool was asked for; an answer is the model's own words.
        return _unnamed(result, started.view) if result.is_error else result

    # --- list_capabilities ---

    @server.tool(annotations=READS, structured_output=False)
    async def list_capabilities(ctx: Context) -> CallToolResult:
        """What can be done through this server — ask a question, ask about pictures, draw or edit a
        picture, transcribe a recording — each with the languages the pool keeps a model of its own
        for, the languages its input must be written in where it says, and whether it is ready
        now."""

        async def work() -> CallToolResult:
            bound = min(settings.max_wait_s, START_WAIT_S)
            try:
                status = await asyncio.wait_for(pool_of(ctx).status(), bound)
            except TimeoutError:
                return refusal(503, "pool_unreachable", f"the pool at {settings.url} did not answer within {bound:g} s",
                               "Try later; if it goes on, tell the person the pool may be down.")
            now = PoolView(status)
            found = now.capabilities(started.offered)
            capacity = status.get("capacity") if isinstance(status.get("capacity"), dict) else {}
            supervisor = status.get("supervisor") if isinstance(status.get("supervisor"), dict) else {}
            lines = []
            if started.problem is not None:
                lines.append(f"When this server started, the pool said nothing of what it serves ({started.problem}), "
                             "so it offers no tool but this one: restart it once the pool answers.")
            if not now.says_models:
                lines.append("This pool does not say what its models do (it is older than this server needs), so no "
                             "tool is offered: tell the person the pool must be upgraded.")
            elif not found:
                lines.append("The pool's operator has chosen no model for any operation this server offers, so "
                             "nothing can be done here yet: tell the person to ask the operator to choose them "
                             "(pool.best in the pool's file).")
            for capability in found:
                lines.append("- " + _capability_line(capability, settings.max_wait_s))
            lines.append(f"Machines ready: {capacity.get('hosts_ready', 'unknown')}"
                         f" (workers busy {capacity.get('workers_busy', '?')} of {capacity.get('workers_total', '?')});"
                         " a hosted API may answer besides them.")
            if supervisor.get("running") is False:
                lines.append("The pool's supervisor is not running: nothing is rented or recovered until it is back.")
            facts = {"capabilities": found, "hosts_ready": capacity.get("hosts_ready"),
                     "workers_total": capacity.get("workers_total"), "workers_busy": capacity.get("workers_busy"),
                     "supervisor_running": supervisor.get("running"),
                     "contract_version": status.get("contract_version")}
            return answer("\n".join(lines), facts)

        return await run("list_capabilities", ctx, None, work)

    # --- ask ---

    async def ask(
        ctx: Context,
        prompt: Annotated[str, Field(description="The question or instruction, as the model is to read it.",
                                     min_length=1)],
        pictures: Annotated[Optional[list[str]], Field(
            description="Pictures to look at, where list_capabilities says pictures can be asked about: each a "
                        "path on this machine, inside the folders the person named (or the output folder), or a "
                        "small data: address. PNG, JPEG or WebP.",
            max_length=8)] = None,
        system: Annotated[Optional[str], Field(description="A system message, where wanted.")] = None,
        max_tokens: Annotated[Optional[int], Field(description="The most the answer may run to, in tokens.",
                                                   ge=1)] = None,
        temperature: Annotated[Optional[float], Field(ge=0, le=2)] = None,
        language: Annotated[Optional[str], Field(**LANGUAGE)] = None,
    ) -> CallToolResult:
        """A question to the pool, with pictures where given; answers with the words of the model the
        pool's operator chose for asking, in the request's language. The pool may send the request to
        a hosted API or a rented machine, as it may any app's, unless the person keeps it on the
        operator's own machines (GPM_MCP_KEEP_ON)."""
        said = language or language_of(prompt)

        async def work() -> CallToolResult:
            choice = (await view_now(ctx)).choose("ask", said)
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
            reply = await pool_of(ctx).chat(choice.model, messages, keep_on=settings.keep_on, **options)
            facts = {"answer": reply.content, "language": said, "wait_s": reply.wait_s, "cost_usd": reply.cost_usd}
            return answer(reply.content, facts)

        return await run("ask", ctx, said, work)

    # --- draw_picture ---

    async def draw_picture(
        ctx: Context,
        prompt: Annotated[str, Field(description="What to draw, or what to change in the pictures given, in a "
                                                 "language list_capabilities says drawing takes.", min_length=1)],
        pictures: Annotated[Optional[list[str]], Field(
            description="One to four pictures to edit, each a path on this machine (inside the folders the "
                        "person named, or the output folder) or a small data: address. Left out: a new picture.",
            min_length=1, max_length=4)] = None,
        mask: Annotated[Optional[str], Field(description="With pictures: a mask picture (PNG) saying where to "
                                                         "change, where the pool's model takes one.")] = None,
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
        language: Annotated[Optional[str], Field(**LANGUAGE)] = None,
    ) -> CallToolResult:
        """A picture drawn from words, or — given one to four pictures — an edit of them, by the model
        the pool's operator chose for pictures. Each picture is written to the output folder and its
        path returned; a small one is also shown inline, so it can be looked at. What a hosted API
        charged is said (cost_usd). Where drawing takes prompts in one language only, a prompt in
        another is refused, saying which to write it in."""
        said = language or language_of(prompt)

        async def work() -> CallToolResult:
            choice = (await view_now(ctx)).choose("draw_picture", said)
            extra = {k: v for k, v in (("seed", seed), ("steps", steps), ("negative_prompt", negative_prompt),
                                       ("quality", quality)) if v is not None}
            pool = pool_of(ctx)
            if pictures:
                images = [files.picture(given)[0] for given in pictures]
                mask_bytes = files.picture(mask, "mask")[0] if mask else None
                made = await pool.edit_image(choice.model, prompt, images, mask=mask_bytes, n=n, size=size,
                                             keep_on=settings.keep_on, **extra)
            else:
                if mask:
                    raise Refused("mask_without_pictures", "a mask was given with no pictures to edit",
                                  "Nothing was sent to the pool. Give the pictures the mask is for, or leave it out.")
                made = await pool.images(choice.model, prompt, n=n, size=size, keep_on=settings.keep_on, **extra)
            return _pictures_answer(made, files, settings, said)

        return await run("draw_picture", ctx, said, work)

    # --- transcribe ---

    async def transcribe(
        ctx: Context,
        recording: Annotated[str, Field(description="The recording's path on this machine, inside the folders the "
                                                    "person named: WAV, FLAC, MP3, Ogg, WebM or M4A.",
                                        min_length=1)],
        language: Annotated[Optional[str], Field(
            pattern=r"^[a-z]{2}$",
            description="The language spoken, as an ISO 639-1 code (en, he, …). Pass it whenever you know it: the "
                        "pool may keep a model of its own for that language, and it is sent with the "
                        "recording. Left out, the pool's default model is used and guesses.")] = None,
        prompt: Annotated[Optional[str], Field(description="Words the recording uses — names, terms — to spell "
                                                           "them right.")] = None,
    ) -> CallToolResult:
        """A recording turned into text by the model the pool's operator chose for transcribing, in
        the recording's language. The recording is read here and sent to the pool; only its
        transcript is returned."""

        async def work() -> CallToolResult:
            choice = (await view_now(ctx)).choose("transcribe", language)
            data, kind = files.recording(recording)
            upload = io.BytesIO(data)
            upload.name = "recording" + RECORDINGS[kind]  # its kind, never the person's file name
            heard = await pool_of(ctx).transcribe(choice.model, upload, language=language, prompt=prompt,
                                                  keep_on=settings.keep_on)
            facts = {"text": heard.text, "language": heard.language or language, "wait_s": heard.wait_s,
                     "cost_usd": heard.cost_usd}
            return answer(heard.text, facts)

        return await run("transcribe", ctx, language, work)

    tools: dict[str, Callable[..., Awaitable[CallToolResult]]] = {
        "ask": ask, "draw_picture": draw_picture, "transcribe": transcribe}

    def offer(app: MCPServer) -> None:
        """The tools whose operation the pool keeps a best model for, for this key; no other."""
        for name in tools:
            try:
                app.remove_tool(name)
            except Exception:  # noqa: BLE001 - not offered before: nothing to take back
                pass
        offered = [name for name in tools if started.view is not None and started.view.offers(name)]
        for name in offered:
            app.add_tool(tools[name], name=name, annotations=MAY_SPEND, structured_output=False)
        started.offered = frozenset(offered)

    def _as_the_capability(result: CallToolResult, tool: str, language: Optional[str],
                           exc: BaseException) -> CallToolResult:
        """A refusal about the model the server chose, said as the capability, with what to tell the
        operator; any other as it came. A wait that ran out and an engine's own refusal are said as
        the capability too: the pool's words for the first name the build, and the second are the
        engine's, which may."""
        facts = result.structured_content or {}
        reason = facts.get("reason")
        operation = OPERATIONS.get(tool)
        if operation is None or not result.is_error:
            return result
        where = f" in {language_named(language)}" if language else ""
        if reason in _ABOUT_THE_MODEL:
            return refusal(facts.get("status"), reason,
                           f"the pool would not serve {operation.doing}{where} with the model its operator chose "
                           "for it", "Nothing more can be done from here: tell the person the pool's operator must "
                           f"fix the model chosen for {operation.doing}{where} (pool.best in the pool's file, or "
                           "the workload's).")
        if reason == "input_not_accepted":
            return refusal(facts.get("status"), reason,
                           f"the model the pool's operator chose for {operation.doing}{where} does not take what "
                           "was sent with it", "Send it without pictures, or a recording of another kind; or tell "
                           "the person to ask the pool's operator for a model that takes it.")
        if isinstance(exc, PoolRequestError) and reason == "generation_timeout":
            return refusal(facts.get("status"), reason,
                           f"the pool's model for {operation.doing}{where} did not finish within the time the pool "
                           "allows it; it was not run again", _todo(result))
        if isinstance(exc, PoolRequestError) and _relayed(exc):
            return refusal(facts.get("status"), reason,
                           f"the engine serving {operation.doing}{where} refused the request "
                           f"(HTTP {facts.get('status')}); its words are not passed on, as they may name the model",
                           _todo(result))
        return result

    return server


def _relayed(exc: PoolRequestError) -> bool:
    """Whether a refusal is an engine's or a hosted API's, relayed as it came — OpenAI's error shape
    with no reason of the pool's at its top — rather than the pool's own."""
    body = exc.body if isinstance(exc.body, dict) else {}
    return isinstance(body.get("error"), dict) and not isinstance(body.get("reason"), str)


def _todo(result: CallToolResult) -> str:
    """The line on what to do that a refusal already carries: its text's last line."""
    texts = [block.text for block in result.content if isinstance(block, TextContent)]
    return texts[0].rsplit("\n", 1)[-1] if texts and "\n" in texts[0] else "Try again, or tell the person."


def _capability_line(capability: dict[str, Any], max_wait_s: float) -> str:
    """A capability, as the agent's model reads it."""
    parts = [f"{capability['capability']} (tool {capability['tool']})"]
    own = [language_named(code) for code in capability["languages"]]
    if capability["every_language"]:
        parts.append("any language" + (f"; {', '.join(own)} with a model of its own" if own else ""))
    else:
        parts.append(f"only in {', '.join(own)}: pass `language`")
    if capability["input_languages"]:
        parts.append("write the input in " + " or ".join(language_named(c) for c in capability["input_languages"]))
    parts.append("ready now" if capability["ready"] else
                 f"not ready now: a call waits for it, up to {max_wait_s:g} s")
    if not capability["offered"]:
        parts.append("not offered by this server until it is restarted")
    return "; ".join(parts) + "."


def _pictures_answer(made: Any, files: Files, settings: Settings, language: Optional[str]) -> CallToolResult:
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
        lines.append("The pool answered with no picture.")
    if made.links_left:
        lines.append(f"Some pictures came only as links the pool could not fetch: {made.links_left}")
    facts = {"files": paths, "inline": inline, "language": language, "wait_s": made.wait_s,
             "cost_usd": made.cost_usd, "links_left": made.links_left}
    head = f"Drew {len(made.pictures)} picture(s)."
    return answer("\n".join([head, *lines]), facts, shown)


def _scrubbed(result: CallToolResult, key: str) -> CallToolResult:
    """The result with the key taken out of every text in it (it never should be in one)."""
    return _each_text(result, lambda text: scrub(text, key))


def _unnamed(result: CallToolResult, view: Optional[PoolView]) -> CallToolResult:
    """The result with every model's name the pool said taken out of its texts, as a refusal quotes
    one: the agent's model is told capabilities, never names (D352)."""
    if view is None:
        return result
    return _each_text(result, view.unsaid)


def _each_text(result: CallToolResult, change: Callable[[str], str]) -> CallToolResult:
    content: list[ContentBlock] = []
    for block in result.content:
        if isinstance(block, TextContent):
            block = block.model_copy(update={"text": change(block.text)})
        elif isinstance(block, ResourceLink):
            block = block.model_copy(update={"uri": change(block.uri), "name": change(block.name)})
        content.append(block)
    return result.model_copy(update={"content": content,
                                     "structured_content": _each_string(result.structured_content, change)})


def _each_string(value: Any, change: Callable[[str], str]) -> Any:
    if isinstance(value, str):
        return change(value)
    if isinstance(value, dict):
        return {_each_string(k, change): _each_string(v, change) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_each_string(item, change) for item in value]
    return value
