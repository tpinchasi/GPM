"""The hub's read-only token goes only to a rented machine that needs it (D395): the pool asks the
hub, without the token, whether anyone can read each repository a machine fetches from, and
an agent without a token waits out the hub's lower rate limit.

No network: every hub here is a stand-in, and every token is made up."""

import asyncio
import dataclasses
import json
import time
from types import SimpleNamespace

import httpx
import pytest
from fakes.harness import EngineSpec, pool_harness
from gpm_agent import modelhub
from gpm_agent.models import ModelWork
from gpm_server import hub_access, hubbuilds
from gpm_server.config import Variant
from gpm_server.db import Database
from gpm_server.hub_access import GATED, PRIVATE, PUBLIC, HubAccess
from gpm_server.providers import default_offer
from gpm_server.supervisor import hostagent
from test_agent import control
from test_container_weights import BUILD, DETECTOR, WITH_WEIGHTS
from test_container_weights import config as container_config
from test_rented_onnx_host import MachineAgent
from test_rented_pytorch_host import COMMIT, DRAWER
from test_trained_models import CHAT, CLASSIFIER, ONNX_BUILD, ONNX_FILE

TOKEN = "hf_not_a_real_read_token"
AGENT_KEY = "gpmg_" + "c" * 64
REPO = "owner/pets-classifier"
OPEN = {"gated": False, "private": False}


class Hub:
    """The hub's API: `says` is what it answers of each repository — a dict, or a status."""

    def __init__(self, **says):
        self.says = {name.replace("__", "/"): said for name, said in says.items()}
        self.asked: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self.answer)

    def answer(self, request):
        self.asked.append(request)
        repo = request.url.path.removeprefix("/api/models/").split("/revision/")[0]
        said = self.says.get(repo, 401)
        if isinstance(said, httpx.Response):
            return said
        return httpx.Response(said) if isinstance(said, int) else httpx.Response(200, json=said)


@pytest.fixture
def database(tmp_path):
    found = Database(tmp_path / "gpm.sqlite3")
    yield found
    found.close()


def access(database, hub):
    found = HubAccess(database)
    found.transport = lambda: hub.transport
    return found


# --- what the hub says ---


async def test_the_answer_is_read_from_the_gated_and_private_fields_asked_without_a_credential(database):
    hub = Hub(o__open=OPEN, o__auto={"gated": "auto", "private": False}, o__manual={"gated": "manual", "private": False},
              o__private={"gated": False, "private": True}, o__refused=403, o__away=503, o__busy=429, o__none=404,
              o__silent={"id": "o/silent"}, o__half={"gated": False})
    known = access(database, hub)
    await known.ask_now([(repo, COMMIT) for repo in hub.says] + [("o/absent", "main")])
    assert {repo: said for (repo, _), (said, _) in known.known.items()} == {
        "o/open": PUBLIC, "o/auto": GATED, "o/manual": GATED, "o/private": PRIVATE, "o/refused": PRIVATE,
        "o/absent": PRIVATE}
    assert {repo for repo, _ in known.failed} == {"o/away", "o/busy", "o/none", "o/silent", "o/half"}
    assert all("authorization" not in request.headers for request in hub.asked)
    assert any(str(request.url).startswith(f"{hubbuilds.hub_url()}/api/models/o/open/revision/{COMMIT}?expand")
               for request in hub.asked)


async def test_a_redirect_is_followed_on_the_hubs_own_host_and_nowhere_else(database):
    hub = Hub(o__renamed=httpx.Response(307, headers={"location": "/api/models/o/new/revision/main"}), o__new=OPEN,
              o__elsewhere=httpx.Response(307, headers={"location": "https://other.example/api/models/o/new"}),
              o__round=httpx.Response(307, headers={"location": "/api/models/o/round/revision/main"}))
    known = access(database, hub)
    await known.ask_now([("o/renamed", "main"), ("o/elsewhere", "main"), ("o/round", "main")])
    assert known.known["o/renamed", "main"][0] == PUBLIC
    assert set(known.failed) == {("o/elsewhere", "main"), ("o/round", "main")}
    assert {request.url.host for request in hub.asked} == {httpx.URL(hubbuilds.hub_url()).host}


async def test_an_answer_is_kept_across_a_restart_asked_again_once_old_and_stands_while_the_hub_is_away(database):
    hub = Hub(o__open=OPEN)
    first = access(database, hub)
    await first.ask_now([("o/open", "main")])

    again = access(database, hub)
    assert again.token_need([("o/open", "main")]).needed is False
    assert len(hub.asked) == 1 and not again._asking, "kept, and not asked again"

    old = time.time() - hub_access.ASK_AGAIN_S - 1
    again.known["o/open", "main"] = (PUBLIC, old)
    hub.says["o/open"] = 503
    assert again.token_need([("o/open", "main")]).needed is False, "the last answer, while it is asked again"
    await asyncio.gather(*again._asking.values())
    assert len(hub.asked) == 2 and again.token_need([("o/open", "main")]).needed is False
    assert len(hub.asked) == 2 and not again._asking, "a question that failed is not asked on every look"

    again.failed.clear()
    hub.says["o/open"] = {"gated": "auto", "private": False}  # gated since
    again.token_need([("o/open", "main")])
    await asyncio.gather(*again._asking.values())
    need = again.token_need([("o/open", "main")])
    assert need.needed is True and need.repositories == ("o/open (gated)",)


async def test_a_machine_needs_the_token_where_one_repository_does_or_the_hub_never_said(database):
    hub = Hub(o__open=OPEN, o__gated={"gated": "manual", "private": False}, o__away=503)
    known = access(database, hub)
    open_, gated, away = ("o/open", "main"), ("o/gated", COMMIT), ("o/away", "main")
    asking = known.token_need([open_])
    assert asking.needed is None and "asking the hub" in asking.why
    await known.ask_now([open_, gated, away])

    assert known.token_need([open_]).needed is False
    both = known.token_need([open_, gated])
    assert both.needed is True and both.repositories == ("o/gated (gated)",) and "o/open" not in both.why
    unsaid = known.token_need([open_, away])
    assert unsaid.needed is True and "the hub did not say" in unsaid.why and "it answered 503" in unsaid.why


async def test_a_question_that_hangs_ends_and_the_token_is_then_placed(database, monkeypatch):
    """A turn that never comes, and a hub that never answers: a machine waits so long and no longer."""
    async def never(*_):
        await asyncio.sleep(60)

    no_turn, no_answer = HubAccess(database), HubAccess(database)
    no_turn.pace, no_answer.transport = never, lambda: httpx.MockTransport(never)
    monkeypatch.setattr(hub_access, "MACHINE_WAIT_S", 0.1)
    monkeypatch.setattr(hub_access, "TIMEOUT_S", 0.05)
    for known, why in ((no_turn, "it has not answered yet"), (no_answer, "it could not be asked: TimeoutError")):
        assert known.token_need([("o/open", "main")]).needed is None
        await asyncio.sleep(0.2)
        need = known.token_need([("o/open", "main")])
        assert need.needed is True and why in need.why
        await asyncio.wait_for(known.ask_now([("o/open", "main")]), 5)
        known.cancel()


async def test_waiting_for_a_turn_is_no_part_of_a_questions_time_and_a_waiting_machine_goes_first(database, monkeypatch):
    """Many repositories at the pool's pace: the last of them is asked long after the first, and
    is public all the same."""
    monkeypatch.setattr(hub_access, "TIMEOUT_S", 0.15)
    hub = Hub(**{f"o__r{n}": OPEN for n in range(12)})
    known = access(database, hub)

    async def paced():
        await asyncio.sleep(0.03)

    known.pace = paced
    many = [(f"o/r{n}", "main") for n in range(12)]
    known.ask(many)
    await asyncio.sleep(0.05)
    assert known.token_need([many[-1]]).needed is None, "a machine waits for the last of them"
    await asyncio.gather(*known._asking.values())
    assert not known.failed and {said for said, _ in known.known.values()} == {PUBLIC} and len(known.known) == 12
    order = [request.url.path.split("/revision/")[0].removeprefix("/api/models/") for request in hub.asked]
    assert order.index("o/r11") <= 2 and order.index("o/r10") == 11


async def test_an_answer_kept_for_another_hub_is_not_this_ones(database, monkeypatch):
    first = access(database, Hub(o__open=OPEN))
    await first.ask_now([("o/open", "main")])
    this = hubbuilds.hub_url()
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:10")
    assert not HubAccess(database).known
    monkeypatch.setenv("HF_ENDPOINT", this)
    assert HubAccess(database).known["o/open", "main"][0] == PUBLIC


async def test_an_answer_larger_than_any_it_could_be_is_not_read(database):
    said = json.dumps({**OPEN, "more": "x" * hub_access.MOST_BYTES}).encode()
    known = access(database, Hub(o__large=httpx.Response(200, content=said)))
    await known.ask_now([("o/large", "main")])
    assert not known.known and "ValueError" in known.failed["o/large", "main"][0]


# --- which repositories count ---


def test_every_repository_a_machines_builds_fetch_counts_once_and_no_other():
    builds = [DRAWER, {"tag": "owner/on-vllm", "engine": "vllm"}, ONNX_BUILD, {**ONNX_BUILD, "tag": "upload/" + "a" * 64}]
    config = SimpleNamespace(catalog={b["tag"]: SimpleNamespace(variants=[Variant.model_validate(b)]) for b in builds})
    every = ["drawer", "owner/on-vllm", ONNX_FILE, "upload/" + "a" * 64]
    assert hub_access.repositories(config, every) == [("owner/drawing-model", COMMIT), (REPO, "main")]
    assert hub_access.repositories(config, every, "onnx") == [(REPO, "main")]
    # A build of several repositories: each counts, at its own commit.
    parts = [{"hub": "owner/a", "revision": "a" * 40}, {"hub": "owner/b", "revision": "b" * 40}]
    draw = config.catalog["drawer"].variants[0]
    config.catalog["drawer"].variants[0] = draw.model_copy(update={
        "weights": [type(draw.repositories()[0]).model_validate(p) for p in parts]})
    assert hub_access.repositories(config, ["drawer"]) == [("owner/a", "a" * 40), ("owner/b", "b" * 40)]

    with_weights = container_config(WITH_WEIGHTS)
    assert hub_access.repositories(with_weights, [WITH_WEIGHTS["tag"]]) == [(WITH_WEIGHTS["weights"]["hub"], "main")]
    assert DETECTOR in with_weights.catalog
    assert hub_access.repositories(container_config(BUILD), [BUILD["tag"]]) == [], "its weights are in its image"


# --- a rented machine ---


class Rented:
    """A pool that rents one ONNX machine, its hub and its agent stand-ins."""

    def __init__(self, pool, monkeypatch, hub, agent=None):
        self.pool, self.fleet, self.hub = pool, pool.supervisor.fleet, hub
        self.agent = agent or MachineAgent(pool.rentable["market-1"].fake)
        self.given: list = []
        #: The hub's address each was given, and what the next installs meet instead of going on.
        self.endpoints: list = []
        self.failures: list = []
        self.fleet._agent_transport = self.agent.transport
        self.fleet.agent_hold_retry_s = 0.01
        self.fleet.hub_read_token = lambda: TOKEN
        pool.supervisor._hub_transport = hub.transport

        async def install(**kwargs):
            if self.failures and self.given:
                raise self.failures.pop(0)
            self.given.append(kwargs["hub_token"])
            self.endpoints.append(kwargs["hub_endpoint"])
            return AGENT_KEY

        async def forward(*_):
            return "http://agent-market-1"

        monkeypatch.setattr(hostagent, "install", install)
        monkeypatch.setattr(self.fleet, "_open_agent_tunnel", forward)

    def rent(self, until, seconds=30):
        self.fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
        self.wait(until, seconds)

    def wait(self, until, seconds=30):
        deadline = time.monotonic() + seconds
        while not until():
            assert time.monotonic() < deadline, [e["summary"] for e in self.pool.supervisor.events.recent(20)]
            self.pool.reprobe()
            time.sleep(0.05)

    @property
    def host(self):
        (found,) = [h for h in self.fleet.hosts.values() if not h.released]
        return found

    def passes(self, count):
        for _ in range(count):
            self.pool.reprobe()
            time.sleep(0.05)

    def ready(self):
        live = [h for h in self.fleet.hosts.values() if not h.released]
        return bool(live) and all(h.state == "ready" for h in live)

    def events(self, kind):
        return self.pool.supervisor.events.recent(50, kind=kind)


@pytest.fixture
def onnx_pool():
    with pool_harness(
        [EngineSpec(id="mac", resident={"chatter:7b"})],
        host_overrides={"mac": {"models": [CHAT]}},
        rentable=[EngineSpec(id="market-1", resident=set(), engine="onnx")],
        model_set=[CLASSIFIER, CHAT],
        catalog={CLASSIFIER: {"variants": [ONNX_BUILD]}, CHAT: {"variants": [{"tag": "chatter:7b"}]}},
        rented={"provider": "fake", "engine": "onnx", "workers": 2, "models": [CLASSIFIER],
                "offer_policy": {"min_disk_gb": 10, "max_all_in_hourly": 0.60}, "bidding": {"premium": 0.02},
                "scale": {"scale_up_after_s": 0}, "teardown": {"idle_minutes": 10}},
        pool_settings={"models_per_host": "declared"},
    ) as pool:
        yield pool


def test_a_machine_whose_builds_anyone_can_read_is_given_no_token_and_it_is_said_once(onnx_pool, monkeypatch):
    rented = Rented(onnx_pool, monkeypatch, Hub(**{"owner__pets-classifier": OPEN}))
    rented.rent(rented.ready)
    assert rented.given == [None]
    (said,) = rented.events("hub_token_not_placed")
    assert "anyone can read what it fetches" in said["summary"] and REPO in said["summary"]
    assert not rented.events("hub_token_placed")
    server = control(onnx_pool)
    try:
        with httpx.Client(base_url=server.base_url, headers={"Authorization": "Bearer gpmx_console"}) as http:
            detail = http.get(f"/pool/hosts/{rented.host.host_id}").json()
    finally:
        server.stop()
    assert detail["agent"]["hub_token"]["given"] is False and REPO in detail["agent"]["hub_token"]["why"]


def test_a_machine_with_a_gated_build_is_given_the_token_and_the_event_names_the_repository(onnx_pool, monkeypatch):
    rented = Rented(onnx_pool, monkeypatch, Hub(**{"owner__pets-classifier": {"gated": "auto", "private": False}}))
    rented.rent(rented.ready)
    assert rented.given == [TOKEN]
    (said,) = rented.events("hub_token_placed")
    assert f"to fetch from {REPO} (gated)" in said["summary"] and TOKEN not in json.dumps(said)
    assert said["numbers"]["repositories"] == [f"{REPO} (gated)"]


def test_a_pass_never_waits_for_the_hub_and_the_agent_goes_on_once_it_has_said(onnx_pool, monkeypatch):
    hub = Hub(**{"owner__pets-classifier": OPEN})
    rented = Rented(onnx_pool, monkeypatch, hub)
    go = asyncio.Event()

    async def held(request):
        await go.wait()
        return hub.answer(request)

    onnx_pool.supervisor._hub_transport = httpx.MockTransport(held)
    rented.rent(lambda: any("asking the hub" in (h.agent_detail or "") for h in rented.fleet.hosts.values()))
    began = time.monotonic()
    onnx_pool.reprobe()
    assert time.monotonic() - began < 5 and rented.given == [], "passes go on meanwhile"
    onnx_pool.loop.loop.call_soon_threadsafe(go.set)
    rented.wait(rented.ready)
    assert rented.given == [None]


class RefusedWithoutToken(MachineAgent):
    """An agent whose hub refuses it the file until it was given the token."""

    given: list = []

    def answer(self, request):
        if request.url.path.endswith("/models") and not self.given[-1]:
            tags = json.loads(request.content)["tags"]
            return httpx.Response(200, json={"engine_answers": True, "surplus": [], "models": [
                {"tag": t, "on_disk": False, "loaded": False,
                 "error": f"the hub refused {REPO} (401); {modelhub.NEEDS_TOKEN}"} for t in tags]})
        return super().answer(request)


def test_a_repository_gated_since_it_was_asked_about_is_asked_again_and_its_machine_kept(onnx_pool, monkeypatch):
    hub = Hub(**{"owner__pets-classifier": OPEN})
    agent = RefusedWithoutToken(onnx_pool.rentable["market-1"].fake)
    rented = Rented(onnx_pool, monkeypatch, hub, agent)
    agent.given = rented.given
    rented.fleet.hub_access.known[REPO, "main"] = (PUBLIC, time.time())
    hub.says[REPO] = {"gated": "manual", "private": False}
    rented.rent(rented.ready)
    assert rented.given == [None, TOKEN], "put on again with the token, on the same machine"
    assert rented.events("hub_token_placed") and len(rented.fleet.hosts) == 1


def test_a_file_refused_while_the_hub_still_says_public_fails_the_machine_in_words(onnx_pool, monkeypatch):
    agent = RefusedWithoutToken(onnx_pool.rentable["market-1"].fake)
    rented = Rented(onnx_pool, monkeypatch, Hub(**{"owner__pets-classifier": OPEN}), agent)
    agent.given = rented.given
    rented.rent(lambda: rented.events("prepare_failed"))
    assert "a gated or private repository needs" in rented.events("prepare_failed")[0]["summary"]
    assert TOKEN not in rented.given


def test_a_machine_given_a_build_that_needs_the_token_later_gets_it(onnx_pool, monkeypatch):
    hub = Hub(**{"owner__pets-classifier": OPEN, "owner__closed": {"gated": "auto", "private": False}})
    rented = Rented(onnx_pool, monkeypatch, hub)
    rented.rent(rented.ready)
    host, fleet = rented.host, rented.fleet
    entry = fleet.config.catalog[CLASSIFIER]
    entry.variants.append(entry.variants[0].model_copy(update={"tag": "owner/closed/model.onnx"}))
    late = onnx_pool.loop.run
    late(fleet.hub_access.ask_now([("owner/closed", "main")]))
    assert late(fleet.give_hub_token_late(host)) is False, "nothing it holds needs one"
    monkeypatch.setattr(fleet, "tags_for", lambda _host: frozenset({ONNX_FILE, "owner/closed/model.onnx"}))
    assert late(fleet.give_hub_token_late(host)) is True
    assert rented.given == [None, TOKEN] and host.agent is not None
    assert host.hub_token["given"] is True and "owner/closed (gated)" in host.hub_token["why"]
    assert late(fleet.give_hub_token_late(host)) is False, "once"


CLOSED = "owner/closed/model.onnx"


class ClosedWithoutToken(MachineAgent):
    """An agent that holds what it can, and is refused the closed build until it was given the token."""

    given: list = []
    opened = False

    def answer(self, request):
        if not request.url.path.endswith("/models") or self.given[-1] or self.opened:
            return super().answer(request)
        tags = json.loads(request.content)["tags"]
        held = [t for t in tags if "/closed/" not in t]
        self.server.start(held)
        self.loaded = held
        return httpx.Response(200, json={"engine_answers": True, "surplus": [], "models": [
            {"tag": t, "on_disk": t in held, "loaded": t in held,
             **({} if t in held else {"error": f"the hub refused {t} (401); {modelhub.NEEDS_TOKEN}"})} for t in tags]})


def no_ssh():
    return hostagent.HostNotReachable("SSH did not get through yet: timed out")


def not_copied():
    return hostagent.AgentInstallFailed("the agent could not be copied: no space left")


def did_not_start():
    return hostagent.AgentInstallFailed("the agent did not start: killed", agent_stopped=True)


FAILURES = pytest.mark.parametrize("failing", [
    [no_ssh] * 9, [not_copied] * 9, [did_not_start] * 9, [did_not_start] + [no_ssh] * 30],
    ids=["no ssh", "not copied", "stopped", "stopped, then no ssh"])


def serving_and_to_be_given_a_closed_build(pool, monkeypatch, agent=ClosedWithoutToken):
    """A machine that serves one build anyone can read, and is now to hold a gated one too."""
    agent = agent(pool.rentable["market-1"].fake)
    hub = Hub(**{"owner__pets-classifier": OPEN, "owner__closed": {"gated": "auto", "private": False}})
    rented = Rented(pool, monkeypatch, hub, agent)
    agent.given = rented.given
    rented.fleet.TOKEN_SPACING_S = pool.supervisor.AGENT_SPACING_S = 0.0
    rented.rent(rented.ready)
    entry = rented.fleet.config.catalog[CLASSIFIER]
    entry.variants.append(entry.variants[0].model_copy(update={"tag": CLOSED}))
    pool.loop.run(rented.fleet.hub_access.ask_now([("owner/closed", "main")]))
    return rented


def hold_the_closed_build_too(rented, monkeypatch):
    monkeypatch.setattr(rented.fleet, "tags_for", lambda _host: frozenset({ONNX_FILE, CLOSED}))


@FAILURES
@pytest.mark.parametrize("times", [1, 2])
def test_a_serving_machine_outlives_tries_that_fail_and_then_gets_the_token(onnx_pool, monkeypatch, failing, times):
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch)
    host = rented.host
    rented.failures = [make() for make in failing[:times]]
    hold_the_closed_build_too(rented, monkeypatch)
    rented.wait(lambda: host.released or CLOSED in host.resident)
    assert rented.host is host and rented.given == [None, TOKEN]
    rented.wait(rented.ready)
    assert host.resident == {ONNX_FILE, CLOSED} and not rented.fleet.set_aside(host) and host.agent_attempts == 0
    assert not rented.events("prepare_failed")


@FAILURES
def test_a_serving_machine_whose_every_try_fails_serves_on_without_the_build(onnx_pool, monkeypatch, failing):
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch)
    host = rented.host
    rented.failures = [make() for make in failing]
    hold_the_closed_build_too(rented, monkeypatch)
    rented.passes(12)
    assert rented.host is host and host.state == "ready" and host.resident == {ONNX_FILE}
    (said,) = rented.events("build_unavailable")
    assert CLOSED in said["summary"] and "owner/closed (gated)" in said["summary"] and TOKEN not in json.dumps(said)
    assert set(rented.fleet.set_aside(host)) == {CLOSED} and rented.given == [None]
    assert len(failing) - len(rented.failures) == 3, "then later: minutes apart, not every pass"
    assert not rented.events("prepare_failed") and not rented.events("released")
    assert (host.agent is None) is (failing[0] is did_not_start), "an agent that still works is kept"
    row = next(r for r in onnx_pool.supervisor.table.all() if r.host_id == host.host_id)
    assert [tag for tag, *_ in row.variants[CLASSIFIER]] == [ONNX_FILE], "not offered there"
    with onnx_pool.client() as client:
        answer = client.post("/v1/predict", json={"model": CLASSIFIER, "inputs": {"image": "aGk="}})
    assert answer.status_code == 200, answer.text


class ClosedSaidLater(ClosedWithoutToken):
    """...and says so on the second ask only: at the first, the closed build is still on its way."""

    holds = 0

    def answer(self, request):
        answer = super().answer(request)
        if not request.url.path.endswith("/models") or CLOSED not in json.loads(request.content)["tags"]:
            return answer
        self.holds += 1
        if self.holds % 2 == 0:
            return answer
        said = answer.json()
        for model in said["models"]:
            model.pop("error", None)
        return httpx.Response(200, json=said)


def facts_missed(rented, times):
    """The next `times` asks for the agent's facts are not answered; everything else is."""
    left, working = [times], rented.agent.transport

    async def answer(request):
        if request.url.path.endswith("/facts") and left[0]:
            left[0] -= 1
            raise httpx.ReadTimeout("nothing came", request=request)
        return await working.handle_async_request(request)

    rented.fleet._agent_transport = httpx.MockTransport(answer)
    return left


def published(rented):
    return next(r for r in rented.pool.supervisor.table.all() if r.host_id == rented.host.host_id)


@pytest.mark.parametrize("agent", [ClosedWithoutToken, ClosedSaidLater], ids=["error at once", "error on the second hold"])
@pytest.mark.parametrize("missed", [1, 2, 3])
def test_a_few_missed_answers_do_not_end_a_machine_with_a_build_set_aside(onnx_pool, monkeypatch, agent, missed):
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch, agent)
    host, fleet = rented.host, rented.fleet
    rented.failures = [no_ssh() for _ in range(30)]
    hold_the_closed_build_too(rented, monkeypatch)
    rented.passes(8)
    assert host.token_tries == 3 and rented.ready()
    left = facts_missed(rented, missed)
    onnx_pool.reprobe()
    assert host.state == "preparing" and not host.resident, "not routed to while its agent says nothing, as before"
    assert published(rented).state == "preparing" and not published(rented).resident
    assert set(fleet.set_aside(host)) == {CLOSED} and fleet.serving(host), "what it was last said to hold stands"
    rented.passes(10)
    assert left == [0] and rented.host is host and host.state == "ready" and host.resident == {ONNX_FILE}
    assert set(fleet.set_aside(host)) == {CLOSED} and TOKEN not in rented.given
    assert not rented.events("prepare_failed") and not rented.events("released")


def test_a_build_last_said_to_be_on_disk_is_not_set_aside_while_the_agent_is_not_heard(onnx_pool, monkeypatch):
    class OnDisk(ClosedWithoutToken):
        def answer(self, request):
            answer = super().answer(request)
            if not request.url.path.endswith("/facts"):
                return answer
            said = answer.json()
            said["engine"]["models_on_disk"] = [{"tag": ONNX_FILE}, {"tag": CLOSED}]
            return httpx.Response(200, json=said)

    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch, OnDisk)
    host, fleet = rented.host, rented.fleet
    onnx_pool.loop.run(fleet.ask_agent(host))
    host.agent_models = None
    monkeypatch.setattr(fleet, "tags_for", lambda _host: frozenset({ONNX_FILE, CLOSED}))
    facts_missed(rented, 1)
    onnx_pool.loop.run(fleet.ask_agent(host))
    assert host.agent_facts is None and fleet.to_fetch(host) == [] and not fleet.set_aside(host)


def test_a_machine_whose_agent_answers_that_it_holds_nothing_is_not_serving(onnx_pool, monkeypatch):
    """Said, not missed, and nothing on its disk either: it is as one still preparing, and asked for
    all its builds."""
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch)
    host, fleet = rented.host, rented.fleet
    rented.failures = [no_ssh() for _ in range(30)]
    hold_the_closed_build_too(rented, monkeypatch)
    rented.passes(8)
    assert set(fleet.set_aside(host)) == {CLOSED}
    rented.agent.loaded = []
    onnx_pool.reprobe()
    assert not fleet.serving(host) and not fleet.set_aside(host)
    rented.wait(lambda: host.released)
    assert CLOSED in rented.events("prepare_failed")[0]["summary"]


class KeepsItOnDisk(ClosedWithoutToken):
    """...and says what is on its disk: the build anyone can read, loaded or not."""

    reloading = [0]

    def answer(self, request):
        if not request.url.path.endswith("/facts"):
            return super().answer(request)
        said = super().answer(request).json()
        said["engine"]["models_on_disk"] = [{"tag": ONNX_FILE}]
        if self.reloading[0]:
            self.reloading[0] -= 1
            said["engine"]["models_loaded"] = []
        return httpx.Response(200, json=said)


class KeepsItOnDiskSaidLater(KeepsItOnDisk, ClosedSaidLater):
    pass


@pytest.mark.parametrize("saved", [TOKEN, None], ids=["tries spent", "no token saved"])
@pytest.mark.parametrize("agent", [KeepsItOnDisk, KeepsItOnDiskSaidLater], ids=["error at once", "error on the second hold"])
@pytest.mark.parametrize("looks", [1, 2, 3])
def test_a_server_that_is_loading_again_does_not_end_a_machine_with_a_build_set_aside(
        onnx_pool, monkeypatch, agent, looks, saved):
    """Its server was started again: it answers, with nothing loaded yet and the build on its disk."""
    monkeypatch.setattr(agent, "reloading", [0])
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch, agent)
    host, fleet = rented.host, rented.fleet
    fleet.hub_read_token = lambda: saved
    rented.failures = [no_ssh() for _ in range(30)]
    hold_the_closed_build_too(rented, monkeypatch)
    rented.passes(8)
    assert rented.ready() and set(fleet.set_aside(host)) == {CLOSED}
    agent.reloading[0] = looks
    onnx_pool.reprobe()
    assert host.state == "preparing" and not published(rented).resident, "not routed to with nothing loaded"
    assert fleet.serving(host) and set(fleet.set_aside(host)) == {CLOSED}
    rented.passes(10)
    assert agent.reloading == [0] and rented.host is host and host.state == "ready" and host.resident == {ONNX_FILE}
    assert not rented.events("prepare_failed") and not rented.events("released")


@pytest.mark.parametrize("saved", [TOKEN, None], ids=["tries spent", "no token saved"])
@pytest.mark.parametrize("comes_back", [True, False])
def test_a_machine_that_serves_a_model_by_another_build_is_ready_only_while_that_one_is_loaded(
        onnx_pool, monkeypatch, saved, comes_back):
    """The catalog lists a gated build first now: set aside, and the one it holds serves the model on."""
    monkeypatch.setattr(KeepsItOnDisk, "reloading", [0])
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch, KeepsItOnDisk)
    host, fleet = rented.host, rented.fleet
    fleet.hub_read_token = lambda: saved
    rented.failures = [no_ssh() for _ in range(300)]
    variants = fleet.config.catalog[CLASSIFIER].variants
    variants.reverse()
    assert fleet.tags_for(host) == {CLOSED} and not host.builds
    rented.passes(8)
    assert rented.ready() and set(fleet.set_aside(host)) == {CLOSED} and fleet.builds_wanted(host) == {ONNX_FILE}
    assert host.resident == {ONNX_FILE} and not fleet.models_aside(host)

    KeepsItOnDisk.reloading[0] = 3 if comes_back else 10**6
    onnx_pool.reprobe()
    assert host.state == "preparing" and not published(rented).resident
    if comes_back:
        rented.wait(rented.ready)
        assert rented.host is host and host.resident == {ONNX_FILE} and not rented.events("released")
        return
    rented.passes(6)
    assert host.state == "preparing" and not host.released, "waited for, and never called ready with nothing loaded"
    fleet.rented.teardown.max_preparing_minutes = 0.001
    rented.wait(lambda: host.released)


def test_a_build_the_catalog_does_not_list_is_never_asked_for(onnx_pool, monkeypatch):
    """Whatever a machine says is on its disk or loaded: only builds the operator's catalog lists for
    its models are asked for, in place of one set aside too."""
    monkeypatch.setattr(KeepsItOnDisk, "reloading", [0])
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch, KeepsItOnDisk)
    host, fleet = rented.host, rented.fleet
    fleet.hub_read_token = lambda: None
    fleet.config.catalog[CLASSIFIER].variants.reverse()
    rented.passes(4)
    assert fleet.builds_wanted(host) == {ONNX_FILE}
    planted = "0/not-the-operators.onnx"  # first by name, on its disk and loaded
    for there in ([planted], [planted, ONNX_FILE], [planted, "chatter:7b", ONNX_FILE]):
        host.last_facts = {"engine": {"models_on_disk": [{"tag": tag} for tag in there]}}
        host.last_held = frozenset(there)
        wanted = fleet.builds_wanted(host)
        assert wanted <= {ONNX_FILE, CLOSED}, wanted


def test_a_machine_with_a_build_set_aside_whose_agent_is_silent_for_good_is_given_up(onnx_pool, monkeypatch):
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch)
    host = rented.host
    rented.failures = [no_ssh() for _ in range(30)]
    hold_the_closed_build_too(rented, monkeypatch)
    rented.passes(8)
    assert set(rented.fleet.set_aside(host)) == {CLOSED}

    async def silent(request):
        raise httpx.ConnectError("nothing answers", request=request)

    rented.fleet._agent_transport = httpx.MockTransport(silent)
    rented.wait(lambda: host.agent_silent >= 2 or host.released)
    assert not host.released, "waited for first"
    rented.wait(lambda: host.released, seconds=10)


def test_an_agent_stopped_just_after_it_was_not_heard_leaves_its_machine_serving(onnx_pool, monkeypatch):
    """Its server runs on and answers: what it held when the agent last said stands."""
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch)
    host = rented.host
    facts_missed(rented, 1)
    onnx_pool.reprobe()
    assert not host.resident
    rented.failures = [did_not_start()] + [no_ssh() for _ in range(30)]
    host.state, rented.fleet.TOKEN_SPACING_S = "preparing", 0.0
    hold_the_closed_build_too(rented, monkeypatch)
    onnx_pool.loop.run(rented.fleet.give_hub_token_late(host))
    assert host.agent is None
    rented.wait(rented.ready)
    assert rented.host is host and host.resident == {ONNX_FILE}


def test_a_machine_that_holds_nothing_the_catalog_lists_any_more_is_not_kept_for_what_it_held(onnx_pool, monkeypatch):
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch)
    host = rented.host
    rented.failures = [no_ssh() for _ in range(9)]
    hold_the_closed_build_too(rented, monkeypatch)
    rented.wait(lambda: rented.fleet.set_aside(host))
    entry = rented.fleet.config.catalog[CLASSIFIER]
    entry.variants[:] = [v for v in entry.variants if v.tag == CLOSED]
    monkeypatch.setattr(rented.fleet, "tags_for", lambda _host: frozenset({CLOSED}))
    rented.wait(lambda: host.released)
    assert "could not serve the model set" in rented.events("released")[0]["summary"]


def test_a_build_gated_after_the_tries_are_spent_is_set_aside_too_and_both_come_once_ssh_is_back(onnx_pool, monkeypatch):
    second = "owner/closed/second.onnx"
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch)
    host, fleet = rented.host, rented.fleet
    entry = fleet.config.catalog[CLASSIFIER]
    entry.variants.append(entry.variants[0].model_copy(update={"tag": second}))
    rented.failures = [no_ssh() for _ in range(3)]
    hold_the_closed_build_too(rented, monkeypatch)
    rented.passes(8)
    assert not rented.failures and set(fleet.set_aside(host)) == {CLOSED}
    monkeypatch.setattr(fleet, "tags_for", lambda _host: frozenset({ONNX_FILE, CLOSED, second}))
    rented.passes(8)
    assert rented.host is host and host.state == "ready" and set(fleet.set_aside(host)) == {CLOSED, second}
    assert rented.given == [None] and not rented.events("prepare_failed"), "its next try is minutes away"
    host.token_tried_at -= fleet.TOKEN_LATER_SPACING_S
    rented.wait(lambda: host.released or host.resident == {ONNX_FILE, CLOSED, second})
    assert rented.host is host and rented.given == [None, TOKEN] and host.token_tries == 0


def test_a_build_leaves_what_is_set_aside_by_itself(onnx_pool, monkeypatch):
    """Its repository was opened to anyone, or it is no longer this machine's: no try, no restart."""
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch)
    host, fleet = rented.host, rented.fleet
    rented.failures = [no_ssh() for _ in range(9)]
    hold_the_closed_build_too(rented, monkeypatch)
    rented.passes(8)
    assert set(fleet.set_aside(host)) == {CLOSED} and host.aside_said == {CLOSED}
    monkeypatch.setattr(fleet, "tags_for", lambda _host: frozenset({ONNX_FILE}))
    assert not fleet.set_aside(host)
    rented.passes(1)
    assert host.token_tries == 0 and not host.aside_said, "a later one is tried, and said, afresh"

    fleet.TOKEN_SPACING_S = 60.0
    hold_the_closed_build_too(rented, monkeypatch)
    rented.passes(3)
    assert set(fleet.set_aside(host)) == {CLOSED}
    rented.agent.opened = True
    rented.hub.says["owner/closed"] = OPEN
    onnx_pool.loop.run(fleet.hub_access.ask_now([("owner/closed", "main")]))
    assert not fleet.set_aside(host)
    rented.wait(lambda: host.released or CLOSED in host.resident)
    assert rented.host is host and rented.given == [None], "fetched without the token"


def test_an_agent_that_was_stopped_is_put_back_though_nothing_needs_the_token_any_more(onnx_pool, monkeypatch):
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch)
    host, fleet = rented.host, rented.fleet
    rented.failures = [did_not_start()] + [no_ssh() for _ in range(2)]
    hold_the_closed_build_too(rented, monkeypatch)
    rented.passes(8)
    assert host.agent is None and host.state == "ready" and not rented.failures
    rented.agent.opened = True
    rented.hub.says["owner/closed"] = OPEN
    onnx_pool.loop.run(fleet.hub_access.ask_now([("owner/closed", "main")]))
    assert set(fleet.set_aside(host)) == {CLOSED}, "no agent to fetch it"
    host.token_tried_at -= fleet.TOKEN_LATER_SPACING_S
    rented.wait(lambda: host.released or CLOSED in host.resident)
    assert rented.host is host and rented.given == [None, None] and host.agent is not None


def test_the_machines_own_view_shows_what_is_set_aside_and_why(onnx_pool, monkeypatch):
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch)
    rented.failures = [no_ssh() for _ in range(9)]
    hold_the_closed_build_too(rented, monkeypatch)
    rented.passes(8)
    server = control(onnx_pool)
    try:
        with httpx.Client(base_url=server.base_url, headers={"Authorization": "Bearer gpmx_console"}) as http:
            detail = http.get(f"/pool/hosts/{rented.host.host_id}").json()
    finally:
        server.stop()
    assert detail["required_tags"] == [ONNX_FILE] and detail["engine"]["not_loaded"] == []
    assert "owner/closed (gated)" in detail["set_aside"][CLOSED] and "SSH did not get through" in detail["set_aside"][CLOSED]
    assert {m["tag"]: m["state"] for m in detail["models"]} == {ONNX_FILE: "loaded", CLOSED: "set aside"}
    assert detail["stage_detail"] == f"ready — serving requests, without {CLOSED}"


@pytest.mark.parametrize("silent_for, kept", [(2, True), (99, False)], ids=["a blip", "for good"])
def test_an_agent_that_goes_silent_is_waited_for_a_few_passes_and_no_longer(onnx_pool, monkeypatch, silent_for, kept):
    rented = Rented(onnx_pool, monkeypatch, Hub(**{"owner__pets-classifier": OPEN}))
    rented.rent(rented.ready)
    host, silent = rented.host, [True]
    working = rented.agent.transport

    async def answer(request):
        if silent[0]:
            raise httpx.ConnectError("nothing answers", request=request)
        return await working.handle_async_request(request)

    rented.fleet._agent_transport = httpx.MockTransport(answer)
    rented.wait(lambda: host.released or host.agent_silent >= silent_for or host.agent_silent >= 3)
    silent[0] = False
    if kept:
        rented.wait(rented.ready)
        assert rented.host is host and host.agent_silent == 0
    else:
        silent[0] = True
        rented.wait(lambda: host.released, seconds=10)


@pytest.mark.parametrize("answer", [503, 429])
def test_a_machine_refused_a_file_while_the_hub_does_not_say_gets_the_token(onnx_pool, monkeypatch, answer):
    """Public when last asked, gated since, and the hub cannot be asked now: the old answer would have
    it, and every machine after it, given up without the token."""
    rented = gated_while_it_prepares(onnx_pool, monkeypatch)
    rented.hub.says[REPO] = answer
    rented.fleet.hub_access.known[REPO, "main"] = (PUBLIC, time.time())
    rented.rent(rented.ready)
    assert rented.given == [None, TOKEN] and len(rented.fleet.hosts) == 1 and not rented.events("prepare_failed")
    assert "the hub did not say" in rented.events("hub_token_placed")[0]["summary"]


# --- a model set aside is not served ---


OTHER, OTHER_FILE = "boats", "owner/boats/model.onnx"


class TwoMachines:
    """A pool that rents ONNX machines for two models; the first machine's installs may fail."""

    def __init__(self, pool, monkeypatch):
        self.pool, self.fleet = pool, pool.supervisor.fleet
        self.hub = Hub(**{"owner__pets-classifier": OPEN, "owner__boats": OPEN, "owner__closed": {"gated": "auto", "private": False}})
        self.given: dict[str, list] = {"market-1": [], "market-2": []}
        self.agents = {name: ClosedWithoutToken(pool.rentable[name].fake) for name in self.given}
        for name, agent in self.agents.items():
            agent.given = self.given[name]
        self.failing = False
        self.fleet._agent_transport = httpx.MockTransport(lambda r: self.agents[r.url.host.removeprefix("agent-")].answer(r))
        self.fleet.agent_hold_retry_s = 0.01
        self.fleet.TOKEN_SPACING_S = 0.0
        self.fleet.hub_read_token = lambda: TOKEN
        pool.supervisor._hub_transport = self.hub.transport
        urls = {pool.rentable[name].server.base_url: name for name in self.given}

        def on(host):
            return urls[host.dial_url.rstrip("/")]

        async def run_on_host(host, command):
            return 0, on(host)

        async def install(**kwargs):
            name = (await kwargs["run"]("which machine"))[1]
            if self.failing and name == self.first:
                raise no_ssh()
            self.given[name].append(kwargs["hub_token"])
            return AGENT_KEY

        async def forward(host_id, *_):
            return f"http://agent-{on(self.fleet.hosts[host_id])}"

        self.on = on
        monkeypatch.setattr(self.fleet, "run_on_host", run_on_host)
        monkeypatch.setattr(hostagent, "install", install)
        monkeypatch.setattr(self.fleet, "_open_agent_tunnel", forward)

    @property
    def live(self):
        return [h for h in self.fleet.hosts.values() if not h.released]

    def wait(self, until, seconds=30):
        deadline = time.monotonic() + seconds
        while not until():
            assert time.monotonic() < deadline, [e["summary"] for e in self.pool.supervisor.events.recent(20)]
            self.pool.reprobe()
            time.sleep(0.05)

    def ask(self, model):
        with self.pool.client() as client:
            return client.post("/v1/predict", json={"model": model, "inputs": {"image": "aGk="}})


@pytest.fixture
def two_machines(monkeypatch):
    other = {**ONNX_BUILD, "tag": OTHER_FILE}
    with pool_harness(
        [EngineSpec(id="mac", resident={"chatter:7b"})],
        host_overrides={"mac": {"models": [CHAT]}},
        rentable=[EngineSpec(id="market-1", resident=set(), engine="onnx"), EngineSpec(id="market-2", resident=set(), engine="onnx")],
        model_set=[CLASSIFIER, OTHER, CHAT],
        catalog={CLASSIFIER: {"variants": [ONNX_BUILD]}, OTHER: {"variants": [other]}, CHAT: {"variants": [{"tag": "chatter:7b"}]}},
        rented={"provider": "fake", "engine": "onnx", "workers": 2, "models": [CLASSIFIER, OTHER],
                "offer_policy": {"min_disk_gb": 10, "max_all_in_hourly": 0.60}, "bidding": {"premium": 0.02},
                "scale": {"scale_up_after_s": 0, "scale_down_after_s": 0}, "teardown": {"idle_minutes": 10, "park_when_idle": False}},
        pool_settings={"models_per_host": "declared"}, extra_config={"limits": {"max_rented_hosts": 4}},
    ) as pool:
        pool.supervisor.fleet.provider.offers.extend(default_offer(f"o-{n}", f"m-{n}") for n in range(2, 6))
        yield TwoMachines(pool, monkeypatch)


def with_a_model_set_aside(two, lease_workers=4):
    """One machine serving both models, one of whose builds is then replaced by a gated one."""
    # The operator's own machine counts towards the lease: what is left is one rented machine's.
    two.fleet.open_lease(workers=lease_workers, max_hours=2, max_spend=2.00, allow_rent=True)
    two.wait(lambda: two.live and all(h.state == "ready" for h in two.live))
    (host,) = two.live
    two.first, two.failing = two.on(host), True
    variants = two.fleet.config.catalog[OTHER].variants
    variants[:] = [variants[0].model_copy(update={"tag": CLOSED})]
    two.pool.state._learn_builds(two.pool.config)  # as the router does when the file changes
    two.pool.loop.run(two.fleet.hub_access.ask_now([("owner/closed", "main")]))
    return host


def own_workers(two):
    return two.pool.supervisor._ready_workers()


def test_a_model_set_aside_is_rented_for_once_and_the_machine_without_it_goes_first(two_machines):
    two = two_machines
    lease = own_workers(two) + 2
    host = with_a_model_set_aside(two, lease)
    two.fleet.TOKEN_SPACING_S = 60.0
    for _ in range(4):
        two.pool.reprobe()
        time.sleep(0.05)
    assert host.state == "ready" and two.fleet.models_aside(host) == {OTHER} and two.fleet.models_served(host) == [CLASSIFIER]
    assert two.live == [host], "nothing is bought while the first tries are made: they take a moment"
    refused = two.ask(OTHER)
    assert refused.status_code == 503 and refused.json()["reason"] == "machine_starting", refused.text
    assert "no machine serves" in refused.json()["detail"], refused.text
    assert two.ask(CLASSIFIER).status_code == 200

    two.fleet.TOKEN_SPACING_S = 0.0
    seen = set()

    def other_served():
        seen.update(two.fleet.hosts)
        return two.ask(OTHER).status_code == 200

    two.wait(other_served)
    (new,) = [h for h in two.fleet.hosts.values() if h is not host]
    assert two.given[two.on(new)] == [TOKEN], "a new machine is given the token as its agent goes on, and serves it"
    for _ in range(25):
        two.pool.reprobe()
        seen.update(two.fleet.hosts)
        time.sleep(0.02)
    assert len(seen) == 2, "one machine, not one a pass"
    assert two.live == [new] and host.released, "the one without it is the one no longer needed"
    assert two.ask(OTHER).status_code == 200 and two.ask(CLASSIFIER).status_code == 200


def test_the_machine_without_a_model_goes_first_even_where_the_other_costs_more(two_machines):
    """Where the operator's own machine serves the model too, nothing else keeps the new one: taken in
    its place, another would be rented for the model again."""
    two = two_machines
    host = with_a_model_set_aside(two, own_workers(two) + 2)
    fleet = two.fleet
    fleet.rented.scale.scale_down_after_s = 600.0
    two.wait(lambda: len(two.live) == 2 and all(h.state == "ready" for h in two.live))
    (new,) = [h for h in two.live if h is not host]
    new.bid_hourly = host.bid_hourly + 0.1
    fleet.only_rented = frozenset()
    fleet.rented.scale.scale_down_after_s = 0.0
    for _ in range(2):
        two.pool.loop.run(fleet.tear_down(fleet.leases.open_leases(), {}, own_workers(two)))
    assert two.live == [new] and host.released


def test_the_counts_leave_out_a_model_set_aside(two_machines):
    two = two_machines
    host = with_a_model_set_aside(two, own_workers(two) + 2)
    fleet = two.fleet
    fleet.config.limits.max_rented_hosts = 1  # nothing more may be rented: it serves on alone
    two.wait(lambda: fleet.short_of_a_model(host))
    for _ in range(5):
        two.pool.reprobe()
    assert two.live == [host] and host.state == "ready"
    fleet.only_rented, fleet.asked_unserved = frozenset({CLASSIFIER, OTHER}), {OTHER: (1, 0), CLASSIFIER: (1, 0)}
    lease = fleet.leases.open_leases()[0]
    assert fleet.unserved_asked() == [OTHER]
    assert fleet.decision_for_model(lease, OTHER).rent, "its workers are not all the lease's"
    host.state = "preparing"  # its agent was not heard for a moment: it comes back without it
    assert fleet.decision_for_model(lease, OTHER).rent
    host.state = "ready"
    assert fleet.shared_demand(lease, 0, 0.0).rented_workers == 0
    assert fleet.alone_serving(host) == [CLASSIFIER]
    host.token_tries = 1
    assert "already on its way" in fleet.decision_for_model(lease, OTHER).reasons[0]
    assert fleet.shared_demand(lease, 0, 0.0).rented_workers == 2, "while the first tries are made"
    assert not two.pool.supervisor.workloads._shared_serves(OTHER)


def test_with_no_token_saved_a_gated_model_is_neither_on_its_way_nor_rented_for(two_machines):
    """No try will be made for it: nothing is said to be starting, and no machine is bought that would
    be refused the file too. A token saved then is given at once."""
    two = two_machines
    fleet, token = two.fleet, [None]
    fleet.hub_read_token = lambda: token[0]
    host = with_a_model_set_aside(two, own_workers(two) + 2)
    two.failing = False
    for _ in range(6):
        two.pool.reprobe()
        time.sleep(0.05)
    assert two.live == [host] and host.state == "ready" and host.token_tries == 0
    assert fleet.models_aside(host) == {OTHER} and fleet.short_of_a_model(host) and fleet.workers_counted([host]) == 0
    events = two.pool.supervisor.events
    (said,) = events.recent(50, kind="build_unavailable")
    assert "owner/closed (gated), and no read-only hub token is saved" in said["summary"]
    (refused,) = events.recent(50, kind="rent_refused")
    assert "owner/closed (gated)" in refused["summary"] and refused["numbers"]["no_hub_token"] == [CLASSIFIER, OTHER]
    two.pool.loop.run(two.pool.state.registry.refresh())
    answer = two.ask(OTHER)
    assert answer.status_code == 503 and answer.json()["reason"] == "no_lease", answer.text
    for detail in (answer.json()["detail"], two.pool.state.no_lease_for(CLOSED, may_use_hosted=False)):
        assert "from a gated or private repository, and the pool holds no read-only hub token" in detail and "starting" not in detail
        assert "(gated)" not in detail and "from owner/" not in detail, "a private repository's name is the operator's"
    assert two.ask(CLASSIFIER).status_code == 200

    # A clip job, or a request from before, may still ask for it: the plan says why nothing comes.
    fleet.only_rented, fleet.asked_unserved = frozenset({CLASSIFIER, OTHER}), {OTHER: (1, 0)}
    (step,) = fleet._plan_for_unserved(fleet.leases.open_leases()[0])
    assert step["would_rent"] is False and "no read-only hub token is saved" in step["no_hub_token"]

    token[0] = TOKEN
    two.wait(lambda: two.ask(OTHER).status_code == 200)
    assert two.live == [host] and len(fleet.hosts) == 1 and two.given[two.on(host)] == [None, TOKEN]


def test_with_no_token_saved_nothing_is_rented_for_a_gated_build_until_it_is_opened(onnx_pool, monkeypatch):
    rented = Rented(onnx_pool, monkeypatch, Hub(**{"owner__pets-classifier": OPEN}))
    fleet, sup = rented.fleet, onnx_pool.supervisor
    fleet.hub_read_token = lambda: None
    fleet.hub_access.known[REPO, "main"] = (GATED, time.time())
    fleet.open_lease(workers=2, max_hours=2, max_spend=2.00, allow_rent=True)
    rented.passes(5)
    assert not fleet.hosts and not rented.hub.asked and list(hub_access.read_not_rented(sup.db)) == [CLASSIFIER]
    assert len(rented.events("rent_refused")) == 1, "once, not on every pass"
    fleet.hub_access.known[REPO, "main"] = (GATED, time.time() - hub_access.ASK_AGAIN_S - 1)
    rented.wait(rented.ready)
    assert rented.given == [None] and hub_access.read_not_rented(sup.db) == {}


def test_what_no_machine_could_fetch_is_refused_only_where_it_is_known(onnx_pool, monkeypatch):
    rented = Rented(onnx_pool, monkeypatch, Hub())
    fleet, known = rented.fleet, rented.fleet.hub_access.known
    fleet.hub_read_token = lambda: None
    assert fleet.hub_token_refusal([CLASSIFIER]) is None, "nothing is known of it"
    known[REPO, "main"] = (PUBLIC, time.time())
    assert fleet.hub_token_refusal([CLASSIFIER]) is None
    known[REPO, "main"] = (PRIVATE, time.time())
    assert f"{REPO} (private or absent)" in fleet.hub_token_refusal([CLASSIFIER])
    monkeypatch.setattr(fleet, "engine_name_for", lambda _builds=None: "vllm")
    assert fleet.hub_token_refusal([CLASSIFIER], {CLASSIFIER: ONNX_FILE}) is None, "its engine is never given one"
    monkeypatch.undo()
    fleet.hub_read_token = lambda: TOKEN
    assert fleet.hub_token_refusal([CLASSIFIER]) is None and fleet.models_no_machine_can_fetch() == {}


def test_a_machine_of_one_model_is_bought_for_another_than_the_one_no_machine_can_fetch(two_machines, monkeypatch):
    two = two_machines
    fleet = two.fleet
    fleet.hub_read_token = lambda: None
    monkeypatch.setattr(type(fleet), "one_model_per_host", property(lambda _: True))
    assert fleet.models_for_new_host() == (CLASSIFIER,)
    fleet.hub_access.known[REPO, "main"] = (GATED, time.time())
    assert fleet.models_for_new_host() == (OTHER,)


def gated_while_it_prepares(pool, monkeypatch):
    hub = Hub(**{"owner__pets-classifier": {"gated": "manual", "private": False}})
    agent = RefusedWithoutToken(pool.rentable["market-1"].fake)
    rented = Rented(pool, monkeypatch, hub, agent)
    agent.given = rented.given
    rented.fleet.TOKEN_SPACING_S = pool.supervisor.AGENT_SPACING_S = 0.0
    rented.fleet.hub_access.known[REPO, "main"] = (PUBLIC, time.time())
    return rented


@FAILURES
@pytest.mark.parametrize("times", [1, 2])
def test_a_preparing_machine_outlives_tries_that_fail(onnx_pool, monkeypatch, failing, times):
    rented = gated_while_it_prepares(onnx_pool, monkeypatch)
    rented.failures = [make() for make in failing[:times]]
    rented.rent(rented.ready)
    assert rented.given == [None, TOKEN] and len(rented.fleet.hosts) == 1 and rented.host.agent_attempts == 0
    assert not rented.events("prepare_failed"), "it did nothing wrong, and its history says so"


@pytest.mark.parametrize("make, words", [
    (no_ssh, "could not be put on again with the hub's token"), (not_copied, "no space left"),
    (did_not_start, "no agent could be installed (the agent did not start: killed)")])
def test_a_preparing_machine_whose_every_try_fails_is_given_up_in_words(onnx_pool, monkeypatch, make, words):
    rented = gated_while_it_prepares(onnx_pool, monkeypatch)
    rented.failures = [make() for _ in range(4 if make is did_not_start else 3)]
    rented.rent(lambda: rented.events("released"))
    assert not rented.failures, "every try was made"
    assert words in rented.events("released")[-1]["summary"], rented.events("released")
    if make is not did_not_start:
        assert words in rented.events("prepare_failed")[-1]["summary"]


def test_the_tries_to_put_a_working_agent_on_again_are_apart(onnx_pool, monkeypatch):
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch)
    host, late = rented.host, onnx_pool.loop.run
    rented.fleet.TOKEN_SPACING_S = 60.0
    hold_the_closed_build_too(rented, monkeypatch)
    rented.failures = [no_ssh() for _ in range(9)]
    def tried(times=4):
        for _ in range(times):
            assert late(rented.fleet.give_hub_token_late(host)) is False, "nothing here waits for it"
        return 9 - len(rented.failures)

    assert tried() == 1 and host.agent is not None
    for made in (2, 3):
        host.token_tried_at -= 60
        assert tried() == made
    host.token_tried_at -= 599
    assert tried() == 3, "minutes apart after the first ones"
    for made in range(4, 8):
        host.token_tried_at -= 600
        assert tried() == made, "and for as long as it serves"


@pytest.mark.parametrize("during", ["install", "forward"])
def test_a_machine_given_up_while_its_agent_is_put_on_again_keeps_no_forward(onnx_pool, monkeypatch, during):
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch)
    host, fleet, opened = rented.host, rented.fleet, []

    class Forward:
        stopped = False

        async def stop(self):
            self.stopped = True

    async def forward(host_id, *_):
        opened.append(Forward())
        host.released = during == "forward" or host.released
        fleet.agent_tunnels[host_id] = opened[-1]
        return "http://agent-market-1"

    async def install(**_):
        host.released = during == "install"
        return AGENT_KEY

    monkeypatch.setattr(fleet, "_open_agent_tunnel", forward)
    monkeypatch.setattr(hostagent, "install", install)
    before = host.agent
    try:
        assert onnx_pool.loop.run(fleet.install_agent(host, again=True)) is True
    finally:
        host.released = False
    assert len(opened) == (during == "forward") and all(f.stopped for f in opened)
    assert host.host_id not in fleet.agent_tunnels and host.agent is before


def taken_back(host):
    """As a supervisor that restarted finds it: its agent's key is gone, and nothing is known of it yet."""
    host.agent = host.agent_facts = host.last_facts = host.agent_models = host.hub_token = None
    host.resident = host.last_held = frozenset()


def test_a_machine_taken_back_with_nothing_left_to_fetch_is_not_given_the_token(onnx_pool, monkeypatch):
    """Its build is gated, and on it: neither waited for nor given, whatever the hub says meanwhile."""
    rented = Rented(onnx_pool, monkeypatch, Hub(**{"owner__pets-classifier": {"gated": "auto", "private": False}}))
    rented.rent(rented.ready)
    host = rented.host
    assert rented.given == [TOKEN]
    rented.fleet.hub_access.known.clear()
    taken_back(host)
    rented.passes(1)
    assert host.state == "ready" and rented.given == [TOKEN, None], "at once: no wait for the hub"
    rented.passes(6)
    assert rented.host is host and rented.given == [TOKEN, None] and not rented.fleet.set_aside(host)


def test_a_machine_taken_back_with_a_gated_build_still_to_fetch_is_given_the_token_once_it_said_so(onnx_pool, monkeypatch):
    rented = serving_and_to_be_given_a_closed_build(onnx_pool, monkeypatch)
    host = rented.host
    hold_the_closed_build_too(rented, monkeypatch)
    taken_back(host)
    rented.wait(lambda: CLOSED in host.resident)
    assert rented.host is host and rented.given == [None, None, TOKEN]


@pytest.mark.parametrize("saved, sent", [(True, hubbuilds.DEFAULT_HUB + ".example"), (False, None)])
def test_the_operators_own_hub_goes_without_the_token_only_while_one_is_saved(onnx_pool, monkeypatch, saved, sent):
    monkeypatch.setenv("HF_ENDPOINT", hubbuilds.DEFAULT_HUB + ".example")
    rented = Rented(onnx_pool, monkeypatch, Hub(**{"owner__pets-classifier": OPEN}))
    if not saved:
        rented.fleet.hub_read_token = lambda: None
    rented.rent(rented.ready)
    assert rented.given == [None] and rented.endpoints == [sent]


def test_the_public_hubs_address_is_not_sent(onnx_pool, monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    rented = Rented(onnx_pool, monkeypatch, Hub(**{"owner__pets-classifier": OPEN}))
    rented.rent(rented.ready)
    assert rented.given == [None] and rented.endpoints == [None]


def test_what_rented_machines_may_fetch_is_asked_about_before_any_is_rented(onnx_pool, monkeypatch):
    hub = Hub(**{"owner__pets-classifier": OPEN})
    rented = Rented(onnx_pool, monkeypatch, hub)
    rented.fleet.hub_read_token = lambda: None
    onnx_pool.reprobe()
    assert not rented.fleet.hub_access._asking, "no token to decide about: nothing is asked"
    rented.fleet.hub_read_token = lambda: TOKEN
    rented.wait(lambda: rented.fleet.hub_access.known)
    assert rented.fleet.hub_access.known[REPO, "main"][0] == PUBLIC and not rented.fleet.hosts
    onnx_pool.reprobe()
    assert len(hub.asked) == 1, "once"


def test_a_wait_for_the_hubs_rate_limit_is_not_a_slow_download(onnx_pool, monkeypatch):
    class Waiting(MachineAgent):
        busy = True

        def answer(self, request):
            if request.url.path.endswith("/models") and self.running:
                tags = json.loads(request.content)["tags"]
                pulling = {"tag": tags[0], "completed_bytes": 0, "total_bytes": 10**9,
                           **({"hub_busy": True} if self.busy else {})}
                return httpx.Response(200, json={"engine_answers": True, "surplus": [], "models": [
                    {"tag": t, "on_disk": False, "loaded": False, "pulling": pulling} for t in tags]})
            return super().answer(request)

    agent = Waiting(onnx_pool.rentable["market-1"].fake)
    rented = Rented(onnx_pool, monkeypatch, Hub(**{"owner__pets-classifier": OPEN}), agent)
    teardown = rented.fleet.rented.teardown
    teardown.min_pull_mbps, teardown.slow_pull_grace_s = 50.0, 0.3
    rented.rent(lambda: sum(path.endswith("/models") for path, _ in agent.asked) >= 0 and rented.given)
    for _ in range(15):
        onnx_pool.reprobe()
        time.sleep(0.05)
    assert not rented.events("host_too_slow"), "nothing moves because the hub said to wait"
    agent.busy = False
    rented.wait(lambda: rented.events("host_too_slow"))


# --- the agent, with no token ---


@pytest.fixture
def no_token(monkeypatch):
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def slept(monkeypatch):
    waits = []

    async def sleep(seconds):
        assert modelhub.hub_busy(), "said while it waits"
        waits.append(seconds)

    monkeypatch.setattr(modelhub.asyncio, "sleep", sleep)
    return waits


async def test_an_agent_waits_out_the_hubs_rate_limit_and_fetches(tmp_path, no_token, slept):
    refusals = [httpx.Response(429, headers={"RateLimit": '"api";r=0;t=42'}), None,
                httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(429), None]

    def answer(request):
        said = refusals.pop(0)
        if said is not None:
            return said
        if "/api/" in request.url.path:
            return httpx.Response(200, json=[{"type": "file", "path": "model.onnx", "size": 4}])
        return httpx.Response(200, content=b"1234")

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
        async for _ in modelhub.fetch("owner/model", tmp_path, client=client):
            pass
    assert slept == [42.0, 7.0, 60.0] and not refusals
    assert (tmp_path / "owner__model" / "model.onnx").read_bytes() == b"1234"
    assert not modelhub.hub_busy()


async def test_a_hub_that_keeps_saying_too_often_is_refused_in_words_after_a_while(no_token, slept):
    client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(429, headers={"RateLimit": '"api";r=0;t=9999'})))
    async with client:
        with pytest.raises(modelhub.HubRefused, match=r"asked too often \(429\).*lower for a machine without a token"):
            await modelhub.listing("owner/model", client=client)
    assert slept == [300.0, 300.0, 300.0]


@pytest.mark.parametrize("status", [401, 403])
async def test_a_file_refused_without_a_token_says_it_is_gated_or_private(tmp_path, no_token, status):
    """A gated repository's listing is answered to anyone; its files are not."""
    def answer(request):
        if "/api/" in request.url.path:
            return httpx.Response(200, json=[{"type": "file", "path": "model.onnx", "size": 4}])
        return httpx.Response(status)

    async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
        with pytest.raises(modelhub.HubRefused, match=rf"refused model.onnx of owner/model \({status}\); a gated or private"):
            async for _ in modelhub.fetch("owner/model", tmp_path, client=client):
                pass


async def test_the_agents_report_says_while_it_waits_for_the_hub():
    class Engine:
        name = "onnx"
        loads_by_restart = False

        async def describe(self, client):
            return {}

    work = ModelWork(Engine(), None, free_disk_bytes=lambda: None, min_free_disk_gb=0, allow_delete=False)
    work.desired = dataclasses.replace(work.desired, tags=("a", "b"))
    work.pulling = {"tag": "a", "completed_bytes": 0, "total_bytes": 10}

    async def pulling():
        report = await work.snapshot()
        return {m["tag"]: m["pulling"] for m in report["models"]}

    assert await pulling() == {"a": work.pulling, "b": None}
    waiting = asyncio.create_task(modelhub._wait_out(60))
    await asyncio.sleep(0)
    assert await pulling() == {"a": {**work.pulling, "hub_busy": True}, "b": None}
    waiting.cancel()
    await asyncio.gather(waiting, return_exceptions=True)
    assert await pulling() == {"a": work.pulling, "b": None}


async def test_a_weights_header_is_done_without_where_the_hub_is_busy(no_token, slept):
    busy = httpx.MockTransport(lambda request: httpx.Response(429, headers={"Retry-After": "60"}))
    async with httpx.AsyncClient(transport=busy) as client:
        assert await modelhub.safetensors_header("owner/model", "a.safetensors", client=client, revision=COMMIT,
                                                 patient=False) is None
    assert slept == []
