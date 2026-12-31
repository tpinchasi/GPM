"""The hub's read-only token goes only to a rented machine that needs it (D395): the pool asks the
hub, without the token, whether anyone can read each repository a machine fetches from, and
an agent without a token waits out the hub's lower rate limit.

No network: every hub here is a stand-in, and every token is made up."""

import asyncio
import json
import time
from types import SimpleNamespace

import httpx
import pytest
from fakes.harness import EngineSpec, pool_harness
from gpm_agent import modelhub
from gpm_server import hub_access, hubbuilds
from gpm_server.config import Variant
from gpm_server.db import Database
from gpm_server.hub_access import GATED, PRIVATE, PUBLIC, HubAccess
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
    assert str(hub.asked[0].url).startswith(f"{hubbuilds.hub_url()}/api/models/o/open/revision/{COMMIT}?expand")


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
    monkeypatch.setattr(hub_access, "TIMEOUT_S", 0.05)
    known = HubAccess(database)

    async def never():
        await asyncio.sleep(60)

    known.pace = never
    assert known.token_need([("o/open", "main")]).needed is None
    await asyncio.sleep(0.2)
    assert known.token_need([("o/open", "main")]).needed is True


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
        self.fleet._agent_transport = self.agent.transport
        self.fleet.agent_hold_retry_s = 0.01
        self.fleet.hub_read_token = lambda: TOKEN
        pool.supervisor._hub_transport = hub.transport

        async def install(**kwargs):
            self.given.append(kwargs["hub_token"])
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
