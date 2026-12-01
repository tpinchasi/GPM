"""A live voice session through the pool (S21): OpenAI's Realtime API relayed over WebSockets with
the pool's one URL and key, every answer held before it can begin and charged from its usage —
through the real router and supervisor, against a fake provider's session.
"""

import asyncio
import json

import httpx
import pytest
from fakes.fake_hosted_api import KEY, FakeHostedApi
from fakes.harness import APP_KEY, BackgroundLoop, EngineSpec, ServerHandle, pool_harness
from gpm_server import media
from gpm_server.config import Price
from gpm_server.router import realtime
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

PRICE = {"input": 4.0, "cached_input": 0.4, "output": 16.0, "audio_input": 32.0, "audio_output": 64.0}
CATALOG = {
    "llama": {"variants": [{"tag": "llama:7b", "engine": "ollama"}]},
    "voice-live": {"variants": [{"tag": "provider-realtime", "engine": "openai-api", "serves": ["realtime"],
                                 "price": PRICE}]},
    "chatty": {"variants": [{"tag": "provider-chat", "engine": "openai-api", "price": {"input": 1.0, "output": 2.0}}]},
}
#: One answer's worst case, and the fake's usage at the session's prices.
MOST = media.most_per_answer(Price.model_validate(PRICE), realtime.MOST_CONTEXT_TOKENS, realtime.MOST_OUT_PER_ANSWER)
ANSWER_COST = (200 * 4.0 + 800 * 32.0 + 100 * 16.0 + 400 * 64.0) / 1e6


@pytest.fixture
def provider():
    loop = BackgroundLoop()
    fake = FakeHostedApi(models=("provider-realtime", "provider-chat"))
    server = ServerHandle(fake.app, loop)
    yield fake, server.base_url
    server.stop()
    loop.stop()


def hosted_pool(monkeypatch, url, *, budget=None):
    monkeypatch.setenv("TEST_HOSTED_KEY", KEY)
    return pool_harness(
        [EngineSpec(id="box", resident={"llama:7b"})],
        model_set=list(CATALOG), catalog=CATALOG,
        extra_hosts=[{"id": "provider", "kind": "hosted", "workers": 4, "capabilities": [],
                      "transport": {"type": "http", "base_url": f"{url}/v1", "bearer_env": "TEST_HOSTED_KEY"}}],
        pool_settings={"bursts": {"hosted": {"after_s": 0.3, "budget": budget or {"per_day": 20.0}}}},
    )


def ws_url(pool, query="model=voice-live"):
    return pool.url.replace("http://", "ws://") + f"/v1/realtime?{query}"


async def talk(url, events, key=APP_KEY, answers=None):
    """Open a session, send `events`, and read until `answers` answers end or the pool closes it."""
    seen = []
    async with connect(url, additional_headers={"Authorization": f"Bearer {key}"}, open_timeout=10) as session:
        seen.append(json.loads(await session.recv()))
        for event in events:
            await session.send(json.dumps(event))
        done = 0
        try:
            while answers is None or done < answers:
                event = json.loads(await asyncio.wait_for(session.recv(), 10))
                seen.append(event)
                done += event["type"] == "response.done"
                if event["type"] == "error" and answers is None:
                    break
        except ConnectionClosed:
            pass
    return seen


def nothing_held(pool, within=5.0):
    """Whether every hold is given back — the router closes its side a moment after the app's."""
    import time

    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        if all(held == pytest.approx(0.0) for held in pool.state.budgets._held.values()):
            return True
        time.sleep(0.05)
    return False


def rows(pool):
    return [r for r in pool.request_log(50) if r["kind"] == "realtime"]


def test_a_session_is_relayed_both_ways_and_each_answer_charged_from_its_usage(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        seen = asyncio.run(talk(ws_url(pool), [{"type": "response.create"}, {"type": "response.create"}], answers=2))
        assert seen[0]["type"] == "session.created" and seen[0]["session"]["model"] == "provider-realtime"
        assert [e["type"] for e in seen[1:]] == ["response.created", "response.output_audio.delta", "response.done"] * 2
        (opened,) = fake.sessions
        assert opened["query"] == {"model": "provider-realtime"}
        assert opened["headers"]["authorization"] == f"Bearer {KEY}", "the provider's key, never the app's"
        assert [e["type"] for e in fake.session_events] == ["response.create", "response.create"]
        charged = rows(pool)
        assert len(charged) == 2 and all(r["cost_usd"] == pytest.approx(ANSWER_COST) for r in charged)
        assert all(r["model_served"] == "provider-realtime" and r["host_id"] == "provider" for r in charged)


def test_a_session_answering_by_itself_ends_when_the_budget_cannot_hold_the_next(monkeypatch, provider):
    fake, url = provider
    fake.answers_by_itself = True
    # An answer held ahead the whole time turn detection is on: after the first is charged, the
    # next cannot be held ahead, and the session ends before the provider could begin one.
    with hosted_pool(monkeypatch, url, budget={"per_day": MOST + ANSWER_COST / 2}) as pool:
        pool.reprobe()
        seen = asyncio.run(talk(ws_url(pool), [{"type": "input_audio_buffer.commit"}]))
        assert [e["type"] for e in seen].count("response.done") == 1
        assert seen[-1]["type"] == "error" and seen[-1]["error"]["code"] == "hosted_budget_spent"
        assert nothing_held(pool)


def test_a_session_needs_its_key_and_a_model_that_holds_sessions(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        for url_, key in ((ws_url(pool), "wrong-key"), (ws_url(pool, "model=chatty"), APP_KEY),
                          (ws_url(pool, "model=voice-live&intent=transcription"), APP_KEY),
                          (ws_url(pool, "intent=transcription"), APP_KEY)):
            with pytest.raises((InvalidStatus, ConnectionClosed)):
                asyncio.run(talk(url_, [], key=key, answers=1))
        assert fake.sessions == [], "nothing refused reached the provider"


def test_a_budget_that_cannot_hold_one_answer_never_opens_a_session(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url, budget={"per_day": MOST * 0.9}) as pool:
        pool.reprobe()
        with pytest.raises((InvalidStatus, ConnectionClosed)):
            asyncio.run(talk(ws_url(pool), [], answers=1))
        assert fake.sessions == []
        assert [r["reason"] for r in rows(pool)] == ["hosted_budget_spent"]


def test_an_answer_the_budget_cannot_hold_is_never_asked_of_the_provider(monkeypatch, provider):
    fake, url = provider
    # Room for one answer, and a little: after the first is charged, the next cannot be held.
    with hosted_pool(monkeypatch, url, budget={"per_day": MOST + ANSWER_COST / 2}) as pool:
        pool.reprobe()

        async def run():
            async with connect(ws_url(pool), additional_headers={"Authorization": f"Bearer {APP_KEY}"}) as session:
                await session.recv()
                await session.send(json.dumps({"type": "response.create"}))
                while json.loads(await session.recv())["type"] != "response.done":
                    pass
                await session.send(json.dumps({"type": "response.create"}))
                return json.loads(await session.recv())

        refused = asyncio.run(run())
        assert refused["type"] == "error" and refused["error"]["code"] == "hosted_budget_spent"
        assert [e["type"] for e in fake.session_events] == ["response.create"], "the second was never sent"
        assert [r["cost_usd"] for r in rows(pool)] == [pytest.approx(ANSWER_COST)]
        status = httpx.get(f"{pool.url}/pool/status", headers={"Authorization": f"Bearer {APP_KEY}"}, timeout=10).json()
        assert status["budgets"]["hosted"]["spent_today_usd"] == pytest.approx(ANSWER_COST, abs=1e-6)
        assert nothing_held(pool), "nothing left held once the session ended"


def test_transcription_inside_a_session_is_refused_and_not_sent(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        turns_on = {"type": "session.update", "session": {"audio": {"input": {"transcription": {"model": "gpt-4o-transcribe"}}}}}
        plain = {"type": "session.update", "session": {"instructions": "be brief"}}
        seen = asyncio.run(talk(ws_url(pool), [turns_on, plain, {"type": "response.create"}], answers=1))
        assert any(e["type"] == "error" and e["error"]["code"] == "transcription_not_relayed" for e in seen)
        assert [e["type"] for e in fake.session_events] == ["session.update", "response.create"]
        assert fake.session_events[0] == plain


def test_transcription_is_caught_however_an_event_spells_it_and_text_only_is_relayed(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        escaped = '{"type":"session.update","session":{"audio":{"input":{"\\u0074ranscription":{"model":"m"}}}}}'
        twice = '{"type":"session.update","session":{"audio":{"input":{"transcription":{"model":"m"}}}},"session":{}}'
        cased = '{"type":"session.update","session":{"audio":{"input":{"Transcription":{"model":"m"}}}}}'

        async def run():
            async with connect(ws_url(pool), additional_headers={"Authorization": f"Bearer {APP_KEY}"}) as session:
                await session.recv()
                codes = []
                for raw in (escaped, twice, cased, "not json"):
                    await session.send(raw)
                    codes.append(json.loads(await session.recv())["error"]["code"])
                await session.send(b"\x00binary")
                codes.append(json.loads(await session.recv())["error"]["code"])
                return codes

        assert asyncio.run(run()) == ["transcription_not_relayed", "ambiguous_event", "ambiguous_event",
                                      "event_not_json", "event_not_json"]
        assert fake.session_events == [], "none of them reached the provider"


def test_an_echo_quoting_an_answers_event_name_neither_charges_nor_leaks_a_hold(monkeypatch, provider):
    fake, url = provider
    with hosted_pool(monkeypatch, url) as pool:
        pool.reprobe()
        said = {"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": '"response.done" "response.created"'}]}}
        seen = asyncio.run(talk(ws_url(pool), [said, {"type": "response.create"}], answers=1))
        assert seen[1]["type"] == "conversation.item.created"
        assert [r["cost_usd"] for r in rows(pool)] == [pytest.approx(ANSWER_COST)], "one answer, charged once"
        assert nothing_held(pool), "the hold ahead is given back once the session closes"


def test_every_answer_asked_for_is_held_before_it_is_sent_and_turn_detection_off_needs_no_hold_ahead():
    from gpm_server.router.budgets import HostedBudgets

    class Log:
        async def record(self, record):
            pass

    class State:
        budgets = HostedBudgets()
        log = Log()

    budget = type("B", (), {"per_request": None, "per_day": MOST * 1.5, "per_month": None})()
    who = type("W", (), {"workload": None, "app": None})()
    first = State.budgets.hold(None, budget, MOST)
    session = realtime.Session(State, who, "m", "t", Price.model_validate(PRICE), budget, first, "h")
    assert not session.hold_for_request(), "the hold ahead is for an answer the provider begins: no room for another"
    assert session.heard_session({"audio": {"input": {"turn_detection": None}}}) and session.ahead is None
    assert session.hold_for_request(), "turn detection off: the hold ahead given back, the request held"
    assert not session.hold_for_request(), "two asked for at once: only one fits"
    assert session.begun()
    assert not session.begun(), "an answer begun with no hold left: cancelled"
    asyncio.run(session.close())
    assert all(held == pytest.approx(0.0) for held in State.budgets._held.values())


def test_only_what_bears_on_the_money_is_read_from_an_event():
    tool = {"type": "function", "name": "f", "parameters": {"type": "object", "properties": {
        "transcription": {"type": "string"}, "Name": {}, "name": {}}}}
    assert realtime._event_problem(json.dumps({"type": "session.update", "session": {"tools": [tool]}}))[0] is None
    assert realtime._event_problem(json.dumps({"type": "response.create",
                                               "response": {"metadata": {"transcription_id": "x"}}}))[0] is None
    assert realtime._event_problem(json.dumps(
        {"type": "session.update", "session": {"audio": {"input": {"transcription": None, "turn_detection": None}}}}))[0] is None
    assert realtime._event_problem(json.dumps({"type": "session.update", "session": {"type": "transcription"}}))[0] \
        == "transcription_not_relayed"
    assert realtime._event_problem(json.dumps({"type": "session.update", "session": {"model": "another"}}))[0] \
        == "model_not_relayed"
    assert realtime._event_problem('{"type":"response.create","TYPE":"session.update"}')[0] == "ambiguous_event"
