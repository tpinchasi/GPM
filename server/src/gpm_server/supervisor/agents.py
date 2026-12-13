"""The supervisor's side of the host agent (docs/spec/host-agent.md).

The pool dials the agent; only the supervisor does, and only on its control pass. An agent is
auxiliary: a host whose agent is silent keeps serving, verified by the probe as it always was,
and **nothing is inferred from the silence** — no capability, no fact, no state.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any, Iterable, Optional

import httpx

#: The capabilities a machine's hardware decides (`config.PLATFORM_CAPABILITIES`, one list for a
#: configured host's agent and a rented host's offer, D303). Anything else in a host's list (a
#: precision a card supports, say) is the operator's statement, and the agent has no opinion on it.
from ..config import PLATFORM_CAPABILITIES, AgentConfig
from ..engines import INPUTS, UNGUIDED
from .upgrades import SWITCH_MARGIN_S, SWITCH_TIMEOUT_CAP_S, switch_bound, well_formed

PROTOCOL = "1"
#: Short on purpose: an agent that does not answer must not stretch the control pass.
_TIMEOUT = httpx.Timeout(connect=2.0, read=4.0, write=4.0, pool=2.0)


@dataclasses.dataclass(frozen=True)
class AgentView:
    """What the last attempt to ask the agent produced."""

    reachable: bool
    detail: Optional[str] = None
    facts: Optional[dict[str, Any]] = None
    #: Where the machine stands against the model set it was asked to hold, when it manages one.
    models: Optional[dict[str, Any]] = None
    asked_at: float = dataclasses.field(default_factory=time.time)
    #: Why the agent refused the set it was last sent, in its own words — None where it took it, or
    #: did not answer.
    refused: Optional[str] = None

    @property
    def derived_capabilities(self) -> Optional[frozenset[str]]:
        """None when the agent is silent or could not tell — which is not "none"."""
        if not self.reachable or self.facts is None:
            return None
        derived = self.facts.get("capabilities")
        return None if derived is None else frozenset(derived) & PLATFORM_CAPABILITIES


async def ask(agent: AgentConfig, *, transport: Optional[httpx.AsyncBaseTransport] = None) -> AgentView:
    if agent.url is None:
        return AgentView(False, "the forward to this host's agent is not open yet")
    key = agent.key()
    if key is None:
        return AgentView(False, f"agent key missing: environment variable {agent.bearer_env} is not set")
    try:
        async with httpx.AsyncClient(
            base_url=agent.url, timeout=_TIMEOUT, verify=agent.verify, transport=transport,
            headers={"Authorization": f"Bearer {key}"},
        ) as client:
            response = await client.get(f"/agent/v{PROTOCOL}/facts")
    except httpx.HTTPError as exc:
        return AgentView(False, f"agent unreachable: {str(exc) or type(exc).__name__}")
    if response.status_code in (401, 403):
        return AgentView(False, "the agent refused the key in " + agent.bearer_env)
    if response.status_code != 200:
        return AgentView(False, f"the agent answered {response.status_code}")
    try:
        facts = response.json()
    except ValueError:
        return AgentView(False, "the agent's answer was not JSON")
    # The host is not trusted: an answer of the wrong shape is no answer, never an exception in
    # the supervisor's pass.
    if not isinstance(facts, dict) or not isinstance(facts.get("agent"), dict) or (
            "engine" in facts and not isinstance(facts["engine"], dict)):
        return AgentView(False, "the agent's answer was not in the shape of its facts")
    spoken = str(facts["agent"].get("protocol"))
    if spoken != PROTOCOL:
        return AgentView(False, f"the agent speaks protocol {spoken}; this pool speaks {PROTOCOL}")
    return AgentView(True, facts=facts)


def _client(agent: AgentConfig, key: str, transport: Optional[httpx.AsyncBaseTransport]) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=agent.url, timeout=_TIMEOUT, verify=agent.verify, transport=transport,
        headers={"Authorization": f"Bearer {key}"},
    )


async def hold(
    agent: AgentConfig, tags: Iterable[str], residency: str,
    *, transport: Optional[httpx.AsyncBaseTransport] = None,
    specs: Optional[dict[str, dict[str, Any]]] = None,
    residency_of: Optional[dict[str, str]] = None,
    out_of_service: bool = False,
) -> Optional[dict[str, Any]]:
    """Where the machine stands, from `hold_answer` — None on any failure."""
    models, _ = await hold_answer(agent, tags, residency, transport=transport, specs=specs,
                                  residency_of=residency_of, out_of_service=out_of_service)
    return models


async def hold_answer(
    agent: AgentConfig, tags: Iterable[str], residency: str,
    *, transport: Optional[httpx.AsyncBaseTransport] = None,
    specs: Optional[dict[str, dict[str, Any]]] = None,
    residency_of: Optional[dict[str, str]] = None,
    out_of_service: bool = False,
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Send the whole desired state; read back where the machine stands. The agent works in
    the background and answers at once, so this never waits on a download. None on any failure:
    the facts call already said whether the agent answers, and the next pass says it all again —
    with, where the agent refused the set, why in its own words.

    `specs`, by tag, are a trained model's declarations (D179, D180) — data, never a path, a URL
    or a command — sent only where there are some, so every other body is as it was.
    `residency_of`, by tag, the builds held otherwise than `residency` says (D272) — sent only
    where there are some, for the same reason. `out_of_service` (D306): the host is out of
    service, and its agent unloads every model of the set and keeps each on disk — sent only
    when it is so."""
    key = agent.key()
    if key is None:
        return None, f"agent key missing: environment variable {agent.bearer_env} is not set"
    body: dict[str, Any] = {"tags": sorted(tags), "residency": residency}
    if specs:
        body["specs"] = specs
    if residency_of:
        body["residency_of"] = dict(sorted(residency_of.items()))
    if out_of_service:
        body["out_of_service"] = True
    try:
        async with _client(agent, key, transport) as client:
            response = await client.put(f"/agent/v{PROTOCOL}/models", json=body)
        if response.status_code == 200:
            return response.json(), None
    except (httpx.HTTPError, ValueError):
        return None, None
    try:
        said = response.json()
    except ValueError:
        said = None
    detail = said.get("detail") if isinstance(said, dict) else None
    return None, printable(detail) if detail else f"it answered {response.status_code}"


async def send_file(
    agent: AgentConfig, digest: str, size: int, chunks: Any,
    *, transport: Optional[httpx.AsyncBaseTransport] = None,
) -> Optional[str]:
    """Send a file uploaded to the pool to the agent (D182): its bytes and its sha256, nothing
    else. None once the agent kept it; otherwise why not, in the agent's words."""
    key = agent.key()
    if key is None:
        return "no key for this agent"
    try:
        async with httpx.AsyncClient(
            base_url=agent.url, verify=agent.verify, transport=transport,
            timeout=httpx.Timeout(30.0, read=600.0, write=600.0),
            headers={"Authorization": f"Bearer {key}"},
        ) as client:
            response = await client.put(f"/agent/v{PROTOCOL}/model-file", content=chunks,
                                        headers={"X-GPM-SHA256": digest, "Content-Length": str(size)})
    except httpx.HTTPError as exc:
        return f"the agent could not be sent the file: {str(exc) or type(exc).__name__}"
    if response.status_code == 200:
        return None
    try:
        said = response.json().get("detail") or response.text
    except ValueError:
        said = response.text
    return f"the agent refused the file ({response.status_code}): {str(said)[:300]}"


async def beat(
    agent, *, transport: Optional[httpx.AsyncBaseTransport] = None
) -> Optional[str]:
    """Postpone the host's dead-man timer through its agent (D63). None on success.

    One request on a connection the pool already holds, in place of an SSH session per host
    per pass. It can only ever postpone a shutdown the pool could equally cause by going
    silent, so there is nothing here to bound.
    """
    key = agent.key()
    if key is None:
        return "no key for this agent"
    try:
        async with _client(agent, key, transport) as client:
            response = await client.post(f"/agent/v{PROTOCOL}/heartbeat")
    except httpx.HTTPError as exc:
        return f"agent unreachable: {str(exc) or type(exc).__name__}"
    if response.status_code != 200:
        return f"the agent answered {response.status_code} to a heartbeat"
    return None


async def delete_model(
    agent: AgentConfig, tag: str, *, transport: Optional[httpx.AsyncBaseTransport] = None
) -> tuple[int, dict[str, Any]]:
    """An operator's explicit act, passed on. The agent has the last word and its words are
    returned as they are."""
    key = agent.key()
    if key is None:
        return 503, {"error": "agent_key_missing", "detail": f"environment variable {agent.bearer_env} is not set"}
    try:
        async with _client(agent, key, transport) as client:
            response = await client.request("DELETE", f"/agent/v{PROTOCOL}/models", json={"tag": tag})
        return response.status_code, response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return 502, {"error": "agent_unreachable", "detail": str(exc) or type(exc).__name__}


#: Unloading one model: the engine gives its memory back in a second or two; longer than the
#: facts' read, since an engine may finish what it was asked first.
_UNLOAD_TIMEOUT = httpx.Timeout(connect=2.0, read=30.0, write=4.0, pool=2.0)


async def unload_model(
    agent: AgentConfig, tag: str, *, transport: Optional[httpx.AsyncBaseTransport] = None
) -> tuple[int, dict[str, Any]]:
    """Ask the agent to unload one idle model (D274): a tag and nothing else. The agent refuses
    one the pool has not named for it, one held pinned, and one serving a request; nothing is ever
    deleted from disk. (status, the agent's answer as an object)."""
    key = agent.key()
    if key is None:
        return 503, {"error": "agent_key_missing", "detail": f"environment variable {agent.bearer_env} is not set"}
    try:
        async with httpx.AsyncClient(
            base_url=agent.url, timeout=_UNLOAD_TIMEOUT, verify=agent.verify, transport=transport,
            headers={"Authorization": f"Bearer {key}"},
        ) as client:
            response = await client.post(f"/agent/v{PROTOCOL}/models/unload", json={"tag": tag})
        answer = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        return 502, {"error": "agent_unreachable", "detail": str(exc) or type(exc).__name__}
    if not isinstance(answer, dict):
        return 502, {"error": "bad_answer", "detail": "the agent's answer was not an object"}
    return response.status_code, answer


#: How long a restart through the agent is waited on where it says no longer bound: the owner's
#: command and then the engine answering, each within the agent's `restart_timeout_s` (120 s).
RESTART_READ_S = 400.0
#: The pool's own wait ran out: the agent may still be restarting the engine (`restart_engine`).
OUTCOME_UNKNOWN = 504


def restart_read_s(install: Any) -> float:
    """How long to wait on one restart through this host's agent: where the agent runs its engine
    itself, as long as it says one start of that engine may take (`switch_bound_s` in
    `engine.install` — a vLLM loads for many minutes) and a margin, capped; else
    `RESTART_READ_S`."""
    bound = switch_bound(install) if isinstance(install, dict) and install.get("allowed") else None
    if bound is None:
        return RESTART_READ_S
    return min(SWITCH_TIMEOUT_CAP_S, max(RESTART_READ_S, bound + SWITCH_MARGIN_S))


async def restart_engine(
    agent: AgentConfig, settings: Optional[dict[str, int]],
    *, read_s: float = RESTART_READ_S, transport: Optional[httpx.AsyncBaseTransport] = None,
) -> tuple[int, dict[str, Any]]:
    """Ask the agent to restart the engine — an operator's restart (D41), or the pool starting an
    engine its owner installed once its models are on disk (D160). `settings` is numbers or
    nothing: the pool never sends the engine a variable name, a value as text, or a command.
    Waits up to `read_s`, as long as a restart may take — so it is only ever awaited in a
    background task, never in the control pass or a request's handler.

    (status, the agent's answer as an object). A wait that ran out is `OUTCOME_UNKNOWN`: the
    request reached the agent, and the restart may still be running there."""
    key = agent.key()
    if key is None:
        return 503, {"error": "agent_key_missing", "detail": f"environment variable {agent.bearer_env} is not set"}
    try:
        async with httpx.AsyncClient(
            base_url=agent.url, verify=agent.verify, transport=transport,
            timeout=httpx.Timeout(connect=2.0, read=read_s, write=10.0, pool=2.0),
            headers={"Authorization": f"Bearer {key}"},
        ) as client:
            response = await client.post(f"/agent/v{PROTOCOL}/engine", json={"settings": settings})
        answer = response.json()
    except httpx.ReadTimeout:
        return OUTCOME_UNKNOWN, {"error": "no_answer_in_time",
                                 "detail": f"the agent did not answer in {read_s:g}s; the engine may still be restarting"}
    except (httpx.HTTPError, ValueError) as exc:
        return 502, {"error": "agent_unreachable", "detail": str(exc) or type(exc).__name__}
    if not isinstance(answer, dict):
        # The host is not trusted: an answer of the wrong shape is no answer, never an exception.
        return 502, {"error": "bad_answer", "detail": "the agent's answer was not an object"}
    return response.status_code, answer


def printable(text: Any, limit: int = 300) -> str:
    """What an agent said, fit for an event: printable characters only, and the end of it when
    long — where a command's output says what went wrong."""
    flat = "".join(ch if ch.isprintable() else " " for ch in str(text)).strip()
    return flat if len(flat) <= limit else "…" + flat[-limit:]


def restart_outcome(status: int, answer: dict[str, Any]) -> tuple[str, str]:
    """How a restart through the agent ended, and the agent's words for it: "done" — it ran and
    the engine answers; "failed" — refused, or its command failed or timed out there; "busy" —
    another restart holds the agent (`restart_in_progress`); "unknown" — the command ran but the
    engine did not answer yet, or the pool stopped waiting: it may still be starting."""
    if status == 200:
        code = answer.get("restart_exit_code")
        words = printable(answer.get("restart_output") or "")
        if isinstance(code, bool) or code != 0:
            return "failed", (f"its restart command exited {code}" if code is not None
                              else "its restart command did not finish") + (f": {words}" if words else "")
        if answer.get("engine_answers") is True:
            return "done", words
        return "unknown", "the restart ran, and the engine was not answering yet" + (f": {words}" if words else "")
    words = printable(answer.get("detail") or answer.get("error") or f"the agent answered {status}")
    if status == 409 and answer.get("error") == "restart_in_progress":
        return "busy", words
    if status == OUTCOME_UNKNOWN:
        return "unknown", words
    return "failed", words


async def set_engine_version(
    agent: AgentConfig, version: str, switch: bool = False,
    *, transport: Optional[httpx.AsyncBaseTransport] = None,
) -> tuple[int, Optional[dict[str, Any]]]:
    """Say which engine version the machine should run, and whether to switch to it now (D151).
    The agent answers at once — a switch happens in the background — with where its versions
    stand. (status, `engine.install`), or (status, None) when it could not be read."""
    key = agent.key()
    if key is None:
        return 503, None
    try:
        async with _client(agent, key, transport) as client:
            response = await client.put(
                f"/agent/v{PROTOCOL}/engine/version", json={"version": version, "switch": bool(switch)}
            )
        answer = response.json()
    except (httpx.HTTPError, ValueError):
        return 502, None
    return response.status_code, answer if isinstance(answer, dict) else None


def install_stands(status: int, install: Any) -> tuple[str, str]:
    """Where an agent's install of its engine stands, for a host that serves nothing until that
    engine runs (D304), and the words for it — from the answer to *set engine version*
    (`set_engine_version`'s status and body) or from `engine.install` in its facts (status 200):

    - "running": a version runs there, so its models can be held;
    - "installing": an install is under way — an error beside it is an attempt before it, being
      tried again — or about to start: nothing runs yet that could hold a model;
    - "failed": an install failed and nothing is trying it now — the agent tries again only once
      minutes have passed and it is asked again — or the machine's owner has not let its agent
      install (`403 installs_not_allowed`, `allowed: false`);
    - "unknown": nothing that can be read, so nothing is concluded from it."""
    if status == 403 and isinstance(install, dict) and install.get("error") == "installs_not_allowed":
        return "failed", "its agent may not install its engine: " + printable(install.get("detail") or "installs are off there")
    if not 200 <= status < 300 or not well_formed(install) or not isinstance(install.get("allowed"), bool):
        return "unknown", ""
    engine = printable(install.get("engine") or "its engine", 40)
    if install["allowed"] is False:
        return "failed", f"its agent may not install {engine}: install_engines is not set in its settings"
    if install.get("running"):
        return "running", f"{engine} {printable(install['running'], 40)} runs"
    working = install.get("working")
    if working:
        version = working.get("version")
        named = f" {printable(version, 40)}" if isinstance(version, str) and version != "latest" else ""
        done, total = working.get("done"), working.get("total")
        size = ""
        if isinstance(total, int) and not isinstance(total, bool) and total > 0:
            size = (f", {done / 1e9:.1f} of {total / 1e9:.1f} GB"
                    if isinstance(done, int) and not isinstance(done, bool) and done > 0 else f", {total / 1e9:.1f} GB")
        return "installing", f"its agent is installing {engine}{named} — {printable(working.get('step') or 'working', 40)}{size}"
    if install.get("error"):
        return "failed", f"its agent could not install {engine}: {printable(install['error'])}"
    return "installing", f"its agent is about to install {engine}"


#: The context lengths an agent takes in a restart's settings (its `engine` verb's bounds).
CONTEXT_BOUNDS = (256, 1_048_576)


def wanted_engine_settings(
    workers: int, models_held: int, cards_per_copy: int = 1, context: Optional[int] = None
) -> dict[str, int]:
    """What this host's engine must run with for the pool's numbers to be true: as many
    requests at once as the host has workers, the whole model set held together, each model
    split across as many cards as it was bought for (D114), and the context it was started with.

    `cards_per_copy` is sent only when it is more than one: an agent from before it existed
    refuses a name it does not know, and one card per copy is what every agent already does.
    `context` is sent when given and inside the agent's bounds: a restart writes the engine's
    numbers afresh, so one sent without it starts the engine at the model's own length — on a
    long-context model, more memory than the card has, and the engine exits."""
    wanted = {"workers": workers, "models_held": max(1, models_held)}
    if cards_per_copy > 1:
        wanted["cards_per_copy"] = cards_per_copy
    if context is not None and not isinstance(context, bool) and CONTEXT_BOUNDS[0] <= context <= CONTEXT_BOUNDS[1]:
        wanted["context"] = int(context)
    return wanted


def model_events(before: Optional[dict[str, Any]], after: Optional[dict[str, Any]]) -> list[tuple[str, str, dict[str, Any]]]:
    """What changed on the machine between two answers, as (kind, summary, numbers). Pure, so
    the decision log's account of a download is tested without one."""
    if not after:
        return []
    was = {m["tag"]: m for m in (before or {}).get("models", [])}
    events = []
    for model in after.get("models", []):
        tag, old = model["tag"], was.get(model["tag"], {})
        if model.get("pulling") and not old.get("pulling"):
            total = model["pulling"].get("total_bytes")
            events.append(("agent_pull_started", f"pulling {tag}", {"total_gb": round(total / 1e9, 2) if total else None}))
        if model.get("on_disk") and old and not old.get("on_disk"):
            events.append(("agent_model_on_disk", f"{tag} is on disk", {"size_gb": round((model.get('size_bytes') or 0) / 1e9, 2)}))
        if model.get("error") and model.get("error") != old.get("error"):
            # Once when a failure begins or what it says changes — never once per attempt. A build
            # the machine's memory cannot take now is told apart (D215 (4)): its numbers are in it.
            kind = "agent_model_does_not_fit" if str(model["error"]).startswith("does_not_fit") else "agent_model_failed"
            events.append((kind, f"{tag}: {model['error']}", {"attempts": model.get("attempts")}))
        elif model.get("error") and _still_failing(model.get("attempts"), old.get("attempts")):
            events.append(("agent_model_still_failing",
                           f"{tag}: still failing after {model['attempts']} attempts{_next_try(model)}: {model['error']}",
                           {"attempts": model["attempts"]}))
        if old.get("error") and not model.get("error") and model.get("tag") == tag:
            tried = old.get("attempts")
            events.append(("agent_model_recovered",
                           f"{tag} works again" + (f", after {tried} failed attempts" if isinstance(tried, int) and tried > 1 else ""),
                           {"attempts": tried}))
    return events


#: The attempts at which a failure still going on is said again: often enough to show it is being
#: tried, rarely enough to keep the log readable (about every 10, then every hour or so, minutes apart).
STILL_FAILING_AT = (5, 10, 20, 30, 50)


def _still_failing(now: Any, before: Any) -> bool:
    if not isinstance(now, int) or now == before:
        return False
    return now in STILL_FAILING_AT or (now > STILL_FAILING_AT[-1] and now % 25 == 0)


def _next_try(model: dict[str, Any]) -> str:
    wait = model.get("retry_in_s")
    return f" (next in {duration_words(wait)})" if isinstance(wait, (int, float)) and wait > 0 else ""


def duration_words(seconds: float) -> str:
    """A wait, roughly: seconds, minutes, or hours."""
    if seconds >= 5400:
        return f"{seconds / 3600:.1f} hours"
    if seconds >= 90:
        return f"{seconds / 60:.0f} minutes"
    return f"{max(seconds, 1):.0f} seconds"


def bring_back(view: Optional[AgentView]) -> Optional[str]:
    """How to bring back an agent that does not answer, in plain words — None while it answers, or
    while what stands in the way is not the agent being down (its key, its forward). The pool only
    dials an agent (D40): it cannot start one, so the machine's owner does (D154)."""
    if view is None or view.reachable or not (view.detail or "").startswith("agent unreachable"):
        return None
    return ("its agent does not answer, and the pool, which only dials it, cannot start it: start it on that "
            "machine with \"gpm-agent serve\"; \"gpm-agent startup add\" there starts it with the machine from then on")


#: Where an out-of-service host's memory stands that the decision log is told of when it comes to
#: be so (D306): where it ends — given back, or kept. Waiting on requests, unloading and an agent not
#: answering are said in the status alone, so an agent that restarts or falls silent meanwhile and
#: gives its memory back again is not said again; its silence has its own event (`agent_unreachable`).
MEMORY_SAID = frozenset({"given_back", "kept"})


def state_not_written(view: Optional[AgentView]) -> Optional[str]:
    """Where an agent could not write its state file (a full disk), in plain words — None where it
    could, or did not say (D306). It holds what it was last sent all the same; restarted before the
    file is written, it reads the older word, which the pool's next set corrects."""
    report = view.models if view is not None and view.reachable and isinstance(view.models, dict) else None
    why = report.get("state_not_written") if report is not None else None
    if not why:
        return None
    holds = "out of service" if report.get("out_of_service") is True else "in service"
    return (f"its agent could not write its state file ({printable(why)}): it holds the host {holds} all the same, "
            "and restarted before the file is written it reads the word before, until the pool's next set")


def older_than_out_of_service(view: Optional[AgentView]) -> bool:
    """Whether the agent's facts show it older than out of service's word (D306): it would take a set
    said out of service for one in service — loading, fetching and deleting by it — so it is sent
    none while its host is out, as before the word. False where it has not answered."""
    return view is not None and isinstance(view.facts, dict) and "out_of_service" not in view.facts


def memory_out_of_service(
    agent: Optional[AgentConfig], view: Optional[AgentView], *, waiting: Optional[str] = None,
    unsettled: Optional[str] = None, held_for_cards: Optional[str] = None,
) -> dict[str, Any]:
    """Where the memory of a host out of service stands (D306), from its agent's last answer: a
    `memory` word, a `detail` for an operator, and the models of its set still `loaded`. Pure.

    - `given_back` — its agent said it unloads out of service, and none of its models is loaded —
      with why, where its engine found none running (a container with no Docker running there);
    - `giving_back` — told, and some still loaded, its agent at work on them;
    - `waiting` — a request is still on it, or the router may yet send it one; or not asked yet;
    - `unknown` — its agent does not answer: told once it does, if it is still out of service;
    - `kept` — nothing will unload them: no agent, one that does not manage its models or is older
      than this, a set held back (D161, D289), or every model loaded is one its agent cannot
      unload (the machine owner's own pin, a vLLM its owner runs), with why."""
    if agent is None:
        return {"memory": "kept", "detail": "it has no agent, so nothing asks its engine to unload what it holds",
                "loaded": []}
    if not agent.manage_models:
        return {"memory": "kept", "detail": "its agent does not manage its models (manage_models: false), so it is "
                                            "not asked to unload them", "loaded": []}
    if view is not None and view.reachable is False:
        down = bring_back(view)
        return {"memory": "unknown", "detail": f"its agent cannot be reached ({view.detail or 'silent'}); its models are "
                                               "unloaded once it answers" + (f" — {down}" if down else ""), "loaded": []}
    if older_than_out_of_service(view) or (view is not None and view.facts is None and isinstance(view.models, dict)
                                           and "out_of_service" not in view.models):
        return {"memory": "kept", "detail": OLDER_AGENT, "loaded": _loaded(view.models if view else None)}
    if unsettled or held_for_cards:
        return {"memory": "kept", "detail": f"its agent is sent no set, so it is not asked to unload it: "
                                            f"{unsettled or held_for_cards}", "loaded": []}
    if waiting is not None or view is None:
        return {"memory": "waiting", "detail": waiting or "its agent has not been asked yet", "loaded": []}
    report = view.models
    if not isinstance(report, dict) or report.get("out_of_service") is not True:
        refused = f"its agent refused it: {view.refused}" if view.refused else "its agent did not say where its models stand"
        return {"memory": "unknown", "detail": f"{refused}; asked again next pass", "loaded": []}
    found = _memory_said(report)
    unwritten = state_not_written(view)
    return {**found, "detail": f"{found['detail']}; {unwritten}"} if unwritten else found


def _memory_said(report: dict[str, Any]) -> dict[str, Any]:
    """Where the memory stands, from the answer of an agent that took the host out of service."""
    left = report.get("left_loaded") if isinstance(report.get("left_loaded"), dict) else {}
    # Each model of its set loaded, and each its agent says it left loaded — a model of the pool's
    # outside the set, or one whose engine could not be stopped while it was still starting.
    loaded = sorted(set(_loaded(report)) | {tag for tag in left if isinstance(tag, str)})
    if report.get("given_back") is False:
        # Told, and not given back once yet: a server still starting holds the card before it says
        # it serves anything, so nothing loaded is not yet memory given back.
        waits = "; ".join(f"{tag}: {str(left[tag])[:300]}" for tag in loaded if tag in left and left[tag] != "still loaded")
        return {"memory": "giving_back", "detail": "its agent is giving its models' memory back"
                                                   + (f": {', '.join(loaded)} still loaded" if loaded else "")
                                                   + (f" — {waits}" if waits else ""),
                "loaded": loaded}
    if not loaded:
        # Where its engine found nothing to stop, its agent says why: a container with no Docker running.
        nothing = report.get("nothing_to_stop")
        if isinstance(nothing, str) and nothing:
            stopped = f": {printable(nothing)}"
        else:
            stopped = "" if report.get("engine_answers") else "; its engine's server is stopped or does not answer"
        return {"memory": "given_back", "detail": f"none of its models is loaded{stopped}; each stays on disk and is "
                                                  "loaded again as configured when it returns to service", "loaded": []}
    why = {tag: str(left[tag])[:300] for tag in loaded if tag in left and left[tag] != "still loaded"}
    could_not = "its agent could not unload " + "; ".join(f"{tag}: {said}" for tag, said in why.items())
    if len(why) == len(loaded):
        return {"memory": "kept", "detail": could_not, "loaded": loaded}
    unloading = [tag for tag in loaded if tag not in why]
    return {"memory": "giving_back", "detail": f"its agent is unloading {', '.join(unloading)}"
                                               + (f"; {could_not}" if why else ""), "loaded": loaded}


OLDER_AGENT = ("its agent is older than this pool and keeps its models loaded out of service, so it is sent "
               "nothing while it is: upgrade gpm-agent there, to 0.60.0 or later")


def _loaded(report: Optional[dict[str, Any]]) -> list[str]:
    """The models of the set an agent's answer says are loaded."""
    models = report.get("models") if isinstance(report, dict) else None
    return sorted({m["tag"] for m in models or []
                   if isinstance(m, dict) and isinstance(m.get("tag"), str) and m.get("loaded") is True})


def residency_unheard(models: Optional[dict[str, Any]], residency_of: dict[str, str]) -> bool:
    """Whether the agent was told models' own residency (D272) and its answer does not say it back
    — an agent older than 0.43.0, which holds every model as the host's `residency` says."""
    return bool(residency_of) and isinstance(models, dict) and "residency_of" not in models


def inputs_said(models: Optional[dict[str, Any]], tags: Iterable[str]) -> dict[str, frozenset[str]]:
    """What each of `tags` takes besides text, where the agent says from the build's own files
    (D143, D282) — only the inputs the pool knows; a build it says nothing of is left out, which
    is not "nothing". Where it also says the build draws without guidance (`unguided: true`,
    D326), `UNGUIDED` is among them — read only beside its `inputs`, which its server says of
    the same plan; a build it says nothing of guidance of takes it, as under an older agent."""
    wanted, found = set(tags), {}
    for model in (models or {}).get("models") or []:
        if not isinstance(model, dict):
            continue
        said = model.get("inputs")
        if model.get("tag") in wanted and isinstance(said, list) and all(isinstance(i, str) for i in said):
            found[model["tag"]] = (frozenset(said) & INPUTS) | (
                {UNGUIDED} if model.get("unguided") is True else frozenset())
    return found


def model_trouble(models: Optional[dict[str, Any]], tags: Iterable[str]) -> Optional[str]:
    """Why the models of `tags` are not there, in the agent's words, with how often it has tried
    and when it tries next — what a host's `last_error` says while it fails; else why one is held
    back while its engine moves to a version that serves it (D367). None where the
    agent reports neither for any of them."""
    wanted = set(tags)
    for model in (models or {}).get("models", []):
        if model.get("tag") in wanted and model.get("error"):
            tried = model.get("attempts")
            count = f"tried {tried} times" if isinstance(tried, int) and tried > 1 else ""
            when = _next_try(model).strip(" ()")
            said = "; ".join(part for part in (count, when) if part)
            return f"{model['tag']}: {printable(model['error'])}" + (f" ({said})" if said else "")
    waiting = waiting_said(models, wanted)
    if waiting:
        tag = sorted(waiting)[0]
        return f"{tag}: {waiting[tag]}"
    return None


def waiting_said(models: Optional[dict[str, Any]], tags: Iterable[str]) -> dict[str, str]:
    """The builds of `tags` the agent holds back while its engine moves to a version that serves
    them, and why, in its words (`waiting` in its report, D367): printable, and short."""
    wanted = set(tags)
    rows = (models or {}).get("models") if isinstance(models, dict) else None
    return {model["tag"]: printable(model["waiting"], 500) for model in rows or []
            if isinstance(model, dict) and model.get("tag") in wanted and isinstance(model.get("waiting"), str)
            and not model.get("error")}


def model_not_ready_words(models: Optional[dict[str, Any]], tag: str, *, on_disk: bool, on_demand: bool) -> str:
    """Why one build of a host's set cannot be served there now, in a few words (D277): the
    agent's failure, with its attempts; its download, how far; else not on disk, or on disk and
    not loaded where it is held pinned. `on_disk` is what the probe found."""
    waiting = waiting_said(models, (tag,))
    if waiting:
        return f"waiting — {waiting[tag]}"
    trouble = model_trouble(models, (tag,))
    if trouble:
        return f"failed — {trouble.removeprefix(f'{tag}: ')}"
    for model in (models or {}).get("models", []):
        if not isinstance(model, dict) or model.get("tag") != tag:
            continue
        pulling = model.get("pulling")
        if isinstance(pulling, dict):
            done, total = pulling.get("completed_bytes"), pulling.get("total_bytes")
            if isinstance(total, int) and total > 0:
                return f"downloading {(done if isinstance(done, int) else 0) / 1e9:.1f} of {total / 1e9:.1f} GB"
            return "downloading"
    if not on_disk:
        return "not on disk"
    return "on disk, not loaded yet" if not on_demand else "on disk"


def platform_of(view: Optional[AgentView], found_before: frozenset[str] = frozenset()) -> Optional[frozenset[str]]:
    """The platform an answering agent's machine has: what it found now, and with it each platform
    it found before (`found_before`) that its answer does not say is gone — a machine does not
    lose its cards between two looks; an `nvidia-smi` that fails during a driver fault leaves its
    cards out for as long as the fault lasts, and taking that for a change would narrow the host's
    set and have its agent delete the builds that need the cards (D289). None where the agent is
    silent, and what was found before where it could not tell.

    Each platform found before is judged on its own, whatever else the answer names (D302). One
    not named now is given up on one answer only: from Linux, where the agent says in so many
    words that no driver is left whose cards it read and cannot now (`cards_unread: false`,
    gpm-agent 0.50.0), and that platform's driver is one the agent tells from none and does not
    give as there (`_drivers_not_here`) — the driver was removed. Any other answer keeps it: a
    failed `nvidia-smi` with the driver still there says `true`; an agent that never noted the
    card says `null` of its make, beside whatever else it names; an agent from before D302 whose
    `rocm-smi` fails does not tell that from no card; and an older agent still says nothing of
    the kind."""
    derived = view.derived_capabilities if view else None
    if not found_before or view is None or not view.reachable:
        return derived
    if derived is None:
        return found_before
    facts = view.facts or {}
    gone: frozenset[str] = frozenset()
    if facts.get("os") == "Linux" and facts.get("cards_unread") is False:
        gone = _drivers_not_here(facts)
    return derived | (found_before - gone)


#: Whose cards each platform's are, as an operator knows them.
CARD_MAKERS = {"cuda": "NVIDIA", "rocm": "AMD"}


def _drivers_not_here(facts: dict[str, Any]) -> frozenset[str]:
    """The platforms whose driver an agent's answer says is not on its machine with cards it read
    there before: each kind its `cards_unread_by_kind` gives as false (D302: NVIDIA's and AMD's) —
    or, from an agent that says `cards_unread` alone, NVIDIA's, the one driver such an agent tells
    from none: its "none" after an AMD card may be a `rocm-smi` that failed. A kind given as null
    is not one of them: its driver is there, and the agent has never read a card of it — after an
    upgrade, cards the agent before it read and this one cannot. A kind whose cards the look read
    is given as false too, and is among what the answer names: `platform_of` asks this only of a
    platform the answer does not name."""
    by_kind = facts.get("cards_unread_by_kind")
    if isinstance(by_kind, dict):
        return frozenset(kind for kind, unread in by_kind.items() if unread is False)
    return frozenset({"cuda"})


def cards_unread(view: Optional[AgentView]) -> bool:
    """Whether an answering agent names no platform while it says it cannot read cards — NVIDIA's
    or AMD's — it has read on this machine before (`cards_unread`, gpm-agent 0.50.0) — a fault,
    not none."""
    facts = view.facts if view is not None and view.reachable else None
    return bool(isinstance(facts, dict) and facts.get("cards_unread") is True and not view.derived_capabilities)


def unread_cards_of(view: Optional[AgentView]) -> str:
    """Whose cards an agent says it cannot read, in words: "NVIDIA", "AMD" or "NVIDIA and AMD", by
    its `cards_unread_by_kind` — NVIDIA's from an agent that says `cards_unread` alone."""
    by_kind = (view.facts or {}).get("cards_unread_by_kind") if view is not None else None
    makers = [maker for kind, maker in CARD_MAKERS.items() if isinstance(by_kind, dict) and by_kind.get(kind) is True]
    return " and ".join(makers) or "NVIDIA"


def effective_capabilities(typed: Iterable[str], view: Optional[AgentView],
                           found_before: frozenset[str] = frozenset()) -> frozenset[str]:
    """What variants are resolved against. The operator's list always stands; where it names no
    platform at all, the platform the agent found fills the gap — the one it found before, where
    its answer now names none (`platform_of`). Never an override: a list that names a platform is
    used as written, and a disagreement is reported (`capability_conflict`) rather than settled
    silently in either direction."""
    typed = frozenset(typed)
    derived = platform_of(view, found_before)
    if derived and not typed & PLATFORM_CAPABILITIES:
        return typed | derived
    return typed


def capability_conflict(typed: Iterable[str], view: Optional[AgentView]) -> Optional[str]:
    derived = view.derived_capabilities if view else None
    stated = frozenset(typed) & PLATFORM_CAPABILITIES
    if derived is None or not stated or stated == derived:
        return None
    return (
        f"configuration says {sorted(stated)} but the agent on the machine found "
        f"{sorted(derived) or 'no accelerator'}; the configured list is in use until it is corrected"
    )
