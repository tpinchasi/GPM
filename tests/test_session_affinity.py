"""A session is offered the host that last answered it, among the hosts it would be given anyway (D244).

Three machines of one kind hold the model; nothing here needs a GPU or a cloud account.
"""

import concurrent.futures

import pytest
from fakes.harness import EngineSpec, pool_harness
from gpm_server.router.affinity import MOST_NAME, Affinity, named

MODEL = "m1"


def chat(**extra):
    return {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "stream": False, **extra}


def three_alike(**kwargs):
    return pool_harness([EngineSpec(id=f"box-{n}", resident={MODEL}, kind="local", workers=2) for n in (1, 2, 3)],
                        model_set=[MODEL], **kwargs)


def ask(client, session=None, **extra):
    return client.post("/api/chat", json=chat(**extra), headers={"X-GPM-Session": session} if session else {})


def test_a_sessions_next_request_goes_to_the_host_that_answered_its_last():
    with three_alike() as pool, pool.client() as client:
        first = ask(client, "talk-a")
        assert first.status_code == 200 and first.headers["X-GPM-Affinity"] == "new"
        home = first.headers["X-GPM-Host"]
        # Load alone would spread these: every host is idle each time, and the first by name wins.
        other = ask(client, "talk-b")
        again = [ask(client, "talk-a") for _ in range(4)]
        assert {r.headers["X-GPM-Host"] for r in again} == {home}
        assert {r.headers["X-GPM-Affinity"] for r in again} == {"kept"}
        assert other.headers["X-GPM-Affinity"] == "new"


def test_two_sessions_each_keep_their_own_host_however_they_interleave():
    with three_alike() as pool, pool.client() as client:
        with concurrent.futures.ThreadPoolExecutor(4) as together:
            # Four at once land on more than one host; each session then stays where it landed.
            first = list(together.map(lambda s: ask(client, s), ["s1", "s2", "s3", "s4"]))
        homes = {f"s{n}": r.headers["X-GPM-Host"] for n, r in enumerate(first, 1)}
        if len(set(homes.values())) < 2:
            pytest.skip("the four did not overlap this time: the next test holds a host busy to be sure")
        for _ in range(3):
            for session, home in homes.items():
                answered = ask(client, session)
                assert (answered.headers["X-GPM-Host"], answered.headers["X-GPM-Affinity"]) == (home, "kept")


def test_a_request_never_waits_for_its_sessions_host():
    with pool_harness([EngineSpec(id="box-1", resident={MODEL}, kind="local", workers=1, chunk_delay_s=0.5),
                       EngineSpec(id="box-2", resident={MODEL}, kind="local", workers=1)],
                      model_set=[MODEL]) as pool, pool.client() as client:
        assert ask(client, "talk-a").headers["X-GPM-Host"] == "box-1"
        with concurrent.futures.ThreadPoolExecutor(2) as together:
            busy = together.submit(ask, client, "someone-else-keeping-box-1-busy")
            import time
            time.sleep(0.15)
            moved = ask(client, "talk-a")
            assert busy.result().headers["X-GPM-Host"] == "box-1"
        assert moved.headers["X-GPM-Host"] == "box-2" and moved.headers["X-GPM-Affinity"] == "moved"
        # And where it moved to is now its host: box-1 is free again and first by load and name,
        # which is where a request with no session goes.
        assert ask(client).headers["X-GPM-Host"] == "box-1"
        after = ask(client, "talk-a")
        assert (after.headers["X-GPM-Host"], after.headers["X-GPM-Affinity"]) == ("box-2", "kept")


def test_a_ranking_rule_is_never_crossed_for_a_session():
    """A local machine comes before a fixed remote one (strict tiers): a session that once
    overflowed to the remote goes back to the local as soon as it is free."""
    with pool_harness([EngineSpec(id="local-1", resident={MODEL}, kind="local", workers=1, chunk_delay_s=0.5),
                       EngineSpec(id="remote-1", resident={MODEL}, kind="fixed-remote", workers=1)],
                      model_set=[MODEL]) as pool, pool.client() as client:
        with concurrent.futures.ThreadPoolExecutor(2) as together:
            busy = together.submit(ask, client)
            import time
            time.sleep(0.15)
            overflow = ask(client, "talk-a")
            busy.result()
        assert overflow.headers["X-GPM-Host"] == "remote-1"
        back = ask(client, "talk-a")
        assert (back.headers["X-GPM-Host"], back.headers["X-GPM-Affinity"]) == ("local-1", "moved")


def test_no_session_named_is_routed_as_before_and_says_nothing():
    with three_alike() as pool, pool.client() as client:
        answers = [ask(client) for _ in range(3)]
        assert all("X-GPM-Affinity" not in r.headers for r in answers)
        assert {r.headers["X-GPM-Host"] for r in answers} == {"box-1"}, "load, then name: as it always was"
        long = ask(client, "x" * (MOST_NAME + 1))
        assert long.status_code == 200 and "X-GPM-Affinity" not in long.headers


def test_it_can_be_turned_off():
    with three_alike(pool_settings={"session_affinity": False}) as pool, pool.client() as client:
        assert "X-GPM-Affinity" not in ask(client, "talk-a").headers


def test_a_session_is_its_models_and_forgotten_after_its_idle_time():
    now = [100.0]
    memory = Affinity(clock=lambda: now[0], most=2)
    app, other = ("w", "app"), ("w", "other-app")
    memory.served((app, "s", "m1"), "box-1")
    assert memory.host_for((app, "s", "m1"), 60) == "box-1"
    assert memory.host_for((app, "s", "m2"), 60) is None, "another model's cache is another machine's"
    assert memory.host_for((other, "s", "m1"), 60) is None, "one app's session is never another's"
    now[0] += 61
    assert memory.host_for((app, "s", "m1"), 60) is None and len(memory) == 0
    for n in range(3):
        memory.served((app, f"s{n}", "m1"), "box-1")
    assert len(memory) == 2 and memory.host_for((app, "s0", "m1"), 60) is None, "the longest unused is let go"
    # Found in review: one caller naming sessions without end pushed out every other's.
    memory.served((other, "theirs", "m1"), "box-9")
    for n in range(50):
        memory.served((app, f"flood{n}", "m1"), "box-1")
    assert memory.host_for((other, "theirs", "m1"), 60) == "box-9"
    # A session past its time is let go when its caller's next is remembered, not only when asked for.
    now[0] += 61
    memory.served((app, "fresh", "m1"), "box-1", 60)
    assert memory.host_for((app, "fresh", "m1"), 60) == "box-1" and len(memory) == 2
    memory.forget((app, "fresh", "m1"), "box-7")
    assert memory.host_for((app, "fresh", "m1"), 60) == "box-1", "forgotten only as the host it is"
    memory.forget((app, "fresh", "m1"), "box-1")
    assert memory.host_for((app, "fresh", "m1"), 60) is None


@pytest.mark.parametrize(("said", "kept"), [("talk", "talk"), ("", None), (None, None), ("x" * MOST_NAME, "x" * MOST_NAME),
                                           ("x" * (MOST_NAME + 1), None)])
def test_a_sessions_name_is_remembered_only_within_its_length(said, kept):
    assert named(said) == kept


def test_the_setting_is_read_by_the_names_the_specification_gives_it():
    from gpm_server.config import PoolSettings

    assert PoolSettings(model_set=["m"]).session_affinity is True
    assert PoolSettings(model_set=["m"], session_affinity="within_tier").session_affinity is True
    assert PoolSettings(model_set=["m"], session_affinity="off").session_affinity is False
    assert PoolSettings(model_set=["m"], session_affinity=False).session_affinity is False
    assert PoolSettings(model_set=["m"], session_affinity="Off").session_affinity is False
    assert PoolSettings(model_set=["m"], session_affinity="on").session_affinity is True
    with pytest.raises(ValueError, match="across_tiers` is not built"):
        PoolSettings(model_set=["m"], session_affinity="across_tiers")


def test_a_session_stays_on_its_host_where_load_alone_would_send_it_elsewhere():
    """Holds without luck: box-1 is kept busy while the session lands on box-2; once box-1 is free
    it is the first by load and name — where a request with no session goes — and the session
    still goes to box-2."""
    import time

    with pool_harness([EngineSpec(id="box-1", resident={MODEL}, kind="local", workers=1, chunk_delay_s=0.5),
                       EngineSpec(id="box-2", resident={MODEL}, kind="local", workers=1)],
                      model_set=[MODEL]) as pool, pool.client() as client:
        with concurrent.futures.ThreadPoolExecutor(2) as together:
            busy = together.submit(ask, client)
            time.sleep(0.15)
            landed = ask(client, "talk-a")
            assert busy.result().headers["X-GPM-Host"] == "box-1"
        assert (landed.headers["X-GPM-Host"], landed.headers["X-GPM-Affinity"]) == ("box-2", "new")
        assert ask(client).headers["X-GPM-Host"] == "box-1", "free again, and first for anyone else"
        for _ in range(3):
            stays = ask(client, "talk-a")
            assert (stays.headers["X-GPM-Host"], stays.headers["X-GPM-Affinity"]) == ("box-2", "kept")
        assert ask(client, "talk-b").headers["X-GPM-Host"] == "box-1", "another session has no host there"


def test_a_host_that_fails_a_sessions_request_is_its_host_no_longer():
    with pool_harness([EngineSpec(id="box-1", resident={MODEL}, kind="local", workers=1),
                       EngineSpec(id="box-2", resident={MODEL}, kind="local", workers=1)],
                      model_set=[MODEL]) as pool, pool.client() as client:
        assert ask(client, "talk-a").headers["X-GPM-Host"] == "box-1"
        pool.stop_engine("box-1")
        retried = ask(client, "talk-a")
        assert retried.status_code == 200
        assert (retried.headers["X-GPM-Host"], retried.headers["X-GPM-Affinity"]) == ("box-2", "moved")
        key = ((None, None), "talk-a", MODEL)
        assert pool.state.affinity.host_for(key, 60) == "box-2"


def test_a_substitute_models_request_does_not_carry_the_sessions_host():
    import dataclasses

    from gpm_server.router.dispatch import Dispatcher, Need

    need = Need(model="a", prefer_host="box-2", substitutes=(("b", 0.0),))
    copies = Dispatcher._substitute_needs(need)
    assert copies and all(copy.prefer_host is None for copy, _ in copies), [dataclasses.asdict(c) for c, _ in copies][:1]
