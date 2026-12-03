"""Answers kept for a session and given again to the same request of it (D245).

A stand-in engine counts what it is asked: a request answered from what was kept never reaches it.
"""

import json
import os
import stat
import time

import pytest
from fakes.fake_ollama import inference_seen
from fakes.harness import EngineSpec, pool_harness
from gpm_server.router import answers

MODEL = "m1"


def caching(tmp_path, **cache):
    return pool_harness([EngineSpec(id="box-1", resident={MODEL}, kind="local", workers=2)], model_set=[MODEL],
                        pool_settings={"answer_cache": {"enabled": True, "directory": str(tmp_path / "kept"), **cache}})


def embed(client, text="hello", session="talk-a", headers=None, **extra):
    return client.post("/v1/embeddings", json={"model": MODEL, "input": text, **extra},
                       headers={**({"X-GPM-Session": session} if session else {}), **(headers or {})})


def asked(pool):
    return len(inference_seen(pool.engines["box-1"].fake))


def settle(pool, tmp_path, entries):
    """The answer is written just after it is given: wait for it."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        found = [f for f in (tmp_path / "kept").rglob("*") if f.is_file() and not f.name.startswith(".")]
        if len(found) >= entries:
            return found
        time.sleep(0.02)
    raise AssertionError(f"{entries} kept answers never appeared")


def test_the_same_request_of_a_session_is_answered_once_by_a_host_and_then_from_what_was_kept(tmp_path):
    with caching(tmp_path) as pool, pool.client() as client:
        first = embed(client)
        assert first.status_code == 200 and first.headers["X-GPM-Cache"] == "miss" and asked(pool) == 1
        settle(pool, tmp_path, 1)
        again = embed(client)
        assert again.status_code == 200 and again.headers["X-GPM-Cache"] == "hit" and asked(pool) == 1
        assert again.content == first.content and again.headers["content-type"] == first.headers["content-type"]
        assert again.headers["X-GPM-Host"] == "box-1" and again.headers["X-GPM-Served-Model"] == first.headers["X-GPM-Served-Model"]
        assert again.headers["X-GPM-Delivery"] == "cache"
        # The same meaning in another key order is the same request; another input is not.
        reordered = client.post("/v1/embeddings", content=json.dumps({"input": "hello", "model": MODEL}),
                                headers={"X-GPM-Session": "talk-a", "content-type": "application/json"})
        assert reordered.headers["X-GPM-Cache"] == "hit"
        assert embed(client, "goodbye").headers["X-GPM-Cache"] == "miss" and asked(pool) == 2
        # Read once: the log is written just after each answer, and a row may land between two readings.
        row = next(r for r in pool.wait_for_log(4) if r["reason"] == "answer_cache")
        assert row["outcome"] == "ok" and row["host_id"] is None and row["session_id"] == "talk-a" and row["kind"] == "embed"


def test_an_answer_is_given_only_inside_the_session_that_got_it(tmp_path):
    with caching(tmp_path) as pool, pool.client() as client:
        embed(client, session="talk-a")
        settle(pool, tmp_path, 1)
        assert embed(client, session="talk-b").headers["X-GPM-Cache"] == "miss"
        none = embed(client, session=None)
        assert "X-GPM-Cache" not in none.headers, "no session named: nothing kept, nothing given"
        assert asked(pool) == 3
        settle(pool, tmp_path, 2)
        assert embed(client, session="talk-a").headers["X-GPM-Cache"] == "hit"
        assert embed(client, session="talk-b").headers["X-GPM-Cache"] == "hit" and asked(pool) == 3


def test_what_is_on_the_disk_is_the_owners_alone_and_says_nothing(tmp_path):
    with caching(tmp_path) as pool, pool.client() as client:
        first = embed(client, "a very recognisable sentence")
        (kept,) = settle(pool, tmp_path, 1)
        sealed = kept.read_bytes()
        assert b"recognisable" not in sealed and first.content not in sealed and b"talk-a" not in sealed
        assert b"embedding" not in sealed and b"box-1" not in sealed and b"application/json" not in sealed
        assert "talk-a" not in kept.name and len(kept.name) == 64
        assert stat.S_IMODE(kept.stat().st_mode) == 0o600 and stat.S_IMODE(kept.parent.stat().st_mode) == 0o700
        assert kept.parent.parent == tmp_path / "kept" / "v1" and stat.S_IMODE(kept.parent.parent.stat().st_mode) == 0o700
        # Damaged, it is no answer: asked of the host again, and the file is gone or written anew.
        kept.write_bytes(sealed[:-1] + bytes([sealed[-1] ^ 1]))
        assert embed(client, "a very recognisable sentence").headers["X-GPM-Cache"] == "miss" and asked(pool) == 2


def test_another_key_another_session_or_another_request_derives_another_entry():
    digest = answers.fingerprint("/v1/embeddings", "application/json", b'{"model":"m","input":"x"}', "m", "b1")
    mine = answers.slot("gpma_mine", "talk", digest)
    assert mine == answers.slot("gpma_mine", "talk", digest)
    for other in (answers.slot("gpma_theirs", "talk", digest), answers.slot("gpma_mine", "walk", digest)):
        assert other.name != mine.name and other.key != mine.key, "another key or session: another name and another lock"
    another = answers.slot("gpma_mine", "talk", answers.fingerprint("/v1/embeddings", "application/json",
                                                                    b'{"model":"m","input":"y"}', "m", "b1"))
    assert another.name != mine.name and another.key == mine.key, "another request of the session: its own name, the session's lock"
    # The same request for other builds of the model, or on another path, is another request.
    assert answers.fingerprint("/v1/embeddings", "application/json", b'{"model":"m","input":"x"}', "m", "b2") != digest
    assert answers.fingerprint("/v1/rerank", "application/json", b'{"model":"m","input":"x"}', "m", "b1") != digest
    assert answers.fingerprint("/v1/embeddings", "application/json", b"not json", "m", "b1") is None


def test_a_key_that_was_rotated_finds_nothing_of_the_old_ones_and_cannot_open_it(tmp_path):
    cache = answers.AnswerCache(tmp_path / "kept")
    digest = answers.fingerprint("/v1/embeddings", "application/json", b'{"model":"m","input":"x"}', "m", "b")
    old, new = answers.slot("gpma_old", "talk", digest), answers.slot("gpma_new", "talk", digest)
    kept = answers.Kept(b"the answer", {"content-type": "application/json"}, "m:1", "box-1", "cls")
    assert cache.put(old, kept) and cache.get(old, 60) == kept, "while the old key is still sent, it still finds its own"
    assert cache.get(new, 60) is None
    # Even told the old entry's name, the new key does not open it — and a file that does not open is removed.
    assert cache.get(answers.Slot(name=old.name, key=new.key), 60) is None and cache.get(old, 60) is None


def test_a_form_is_the_same_request_whatever_its_boundary_and_another_file_is_another():
    def form(boundary, sound=b"RIFFsound"):
        return (f"multipart/form-data; boundary={boundary}",
                (f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm\r\n"
                 f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
                 f"Content-Type: audio/wav\r\n\r\n").encode() + sound + f"\r\n--{boundary}--\r\n".encode())

    one = answers.fingerprint("/v1/audio/transcriptions", *form("aaa111"), "m", "b")
    assert one is not None and one == answers.fingerprint("/v1/audio/transcriptions", *form("zzz999"), "m", "b")
    assert one != answers.fingerprint("/v1/audio/transcriptions", *form("aaa111", b"RIFFother"), "m", "b")
    assert answers.fingerprint("/v1/audio/transcriptions", "multipart/form-data; boundary=x", b"not a form", "m", "b") is None


@pytest.mark.parametrize(("kind", "asked_for", "streaming", "seeded", "kept"), [
    ("transcribe", None, False, False, True), ("embed", None, False, False, True), ("rerank", None, False, False, True),
    ("predict", None, False, False, False), ("predict", "use", False, False, True), ("speech", None, False, False, True),
    ("chat", None, False, False, False), ("chat", "use", False, False, True), ("chat", "use", True, False, False),
    ("image", None, False, False, False), ("image", None, False, True, True),
    ("embed", "off", False, False, False), ("embed", "OFF ", False, False, False), ("realtime", None, False, False, False),
])
def test_which_answers_are_kept(kind, asked_for, streaming, seeded, kept):
    assert answers.wanted(kind, asked_for, streaming, seeded) is kept


def test_a_chat_answer_is_kept_only_where_the_app_asks_and_never_a_stream(tmp_path):
    def chat(client, headers=None, **extra):
        return client.post("/v1/chat/completions", json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}], **extra},
                           headers={"X-GPM-Session": "talk-a", **(headers or {})})

    with caching(tmp_path) as pool, pool.client() as client:
        assert "X-GPM-Cache" not in chat(client).headers and "X-GPM-Cache" not in chat(client).headers
        assert chat(client, {"X-GPM-Cache": "use"}).headers["X-GPM-Cache"] == "miss"
        settle(pool, tmp_path, 1)
        before = asked(pool)
        hit = chat(client, {"X-GPM-Cache": "use"})
        assert hit.headers["X-GPM-Cache"] == "hit" and asked(pool) == before and hit.json()["choices"]
        assert "X-GPM-Cache" not in chat(client, {"X-GPM-Cache": "use"}, stream=True).headers
        assert "X-GPM-Cache" not in embed(client, headers={"X-GPM-Cache": "off"}).headers


def test_an_answer_past_its_idle_time_is_asked_again_and_the_whole_is_held_to_its_size(tmp_path):
    now = [1000.0]
    cache = answers.AnswerCache(tmp_path / "kept", clock=lambda: now[0])
    digests = [answers.fingerprint("/v1/embeddings", "application/json", json.dumps({"input": n}).encode(), "m", "b")
               for n in range(4)]
    slots = [answers.slot("gpma_k", "talk", d) for d in digests]
    for at in slots:
        now[0] += 1
        assert cache.put(at, answers.Kept(b"x" * 1000, {"content-type": "application/json"}, "m", "box", "cls"))
    now[0] += 10
    assert cache.get(slots[0], 60) is not None
    assert cache.sweep(60, most_bytes=2500, force=True) == 2, "over its size: the oldest go first"
    assert cache.get(slots[0], 60) is None and cache.get(slots[1], 60) is None and cache.get(slots[3], 60) is not None
    # Given again and again, an answer is still kept no longer than its time from when it was kept.
    for _ in range(5):
        now[0] += 10
        assert cache.get(slots[3], 60) is not None
    now[0] += 5
    assert cache.get(slots[3], 60) is None, "past its time, though it was asked for all along"
    assert cache.sweep(60, most_bytes=10**9, force=True) == 1 and not [f for f in (tmp_path / "kept").rglob("*") if f.is_file()]


def test_an_answer_larger_than_the_largest_kept_is_given_and_not_kept_and_a_refusal_never_is(tmp_path):
    with caching(tmp_path, max_entry_mb=0.00001) as pool, pool.client() as client:
        assert embed(client).headers["X-GPM-Cache"] == "miss"
        time.sleep(0.3)
        assert embed(client).headers["X-GPM-Cache"] == "miss" and asked(pool) == 2
    with caching(tmp_path) as pool, pool.client() as client:
        refused = client.post("/v1/embeddings", json={"model": "no-such-model", "input": "x"}, headers={"X-GPM-Session": "t"})
        assert refused.status_code >= 400 and not (tmp_path / "kept").exists()


def test_it_is_off_unless_the_operator_turns_it_on(tmp_path):
    plain = pool_harness([EngineSpec(id="box-1", resident={MODEL}, kind="local", workers=2)], model_set=[MODEL])
    with plain as pool, pool.client() as client:
        assert "X-GPM-Cache" not in embed(client).headers and "X-GPM-Cache" not in embed(client).headers
        assert asked(pool) == 2 and not os.path.exists(pool.state.db.path.parent / "answer-cache")


def test_only_the_caches_own_entries_are_ever_removed_and_the_operators_directory_is_left_as_it_is(tmp_path):
    """Found in review: pointed at a directory holding other things, the sweep removed them and
    the directory was made owner-only."""
    shared = tmp_path / "shared"
    (shared / "photos").mkdir(parents=True)
    (shared / "ab").mkdir()
    old = time.time() - 5 * 3600
    theirs = [shared / "photos" / "keep-me.jpg", shared / "ab" / "notes.txt", shared / "top.txt"]
    for file in theirs:
        file.write_bytes(b"x" * 5000)
        os.utime(file, (old, old))
    os.chmod(shared, 0o755)
    cache = answers.AnswerCache(shared)
    at = answers.slot("gpma_k", "talk", answers.fingerprint("/v1/embeddings", "application/json", b'{"input":1}', "m", "b"))
    assert cache.put(at, answers.Kept(b"y" * 3000, {"content-type": "application/json"}, "m", "box", "cls"))
    (cache.own / at.name[:2] / "not-an-entry.txt").write_bytes(b"z")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / ("f" * 64)).write_bytes(b"w")
    os.symlink(elsewhere, cache.own / "ff")
    assert cache.sweep(4 * 3600, most_bytes=0, force=True) == 1 and cache.clear() == 0
    assert all(file.exists() for file in theirs) and (elsewhere / ("f" * 64)).exists()
    assert (cache.own / at.name[:2] / "not-an-entry.txt").exists()
    assert stat.S_IMODE(shared.stat().st_mode) == 0o755 and stat.S_IMODE(cache.own.stat().st_mode) == 0o700


def test_a_header_that_chooses_what_answers_makes_it_another_request(tmp_path):
    """Found in review: an answer from one build was given to a request pinned to another."""
    with caching(tmp_path) as pool, pool.client() as client:
        first = embed(client)
        settle(pool, tmp_path, 1)
        assert embed(client).headers["X-GPM-Cache"] == "hit"
        pinned = embed(client, headers={"X-GPM-Runtime-Class": "no-such-class"})
        assert pinned.status_code == 503 and pinned.json()["reason"] == "no_eligible_host"
        own = embed(client, headers={"X-GPM-Runtime-Class": first.headers["X-GPM-Runtime-Class"]})
        assert own.status_code == 200 and own.headers["X-GPM-Cache"] == "miss"
    plain = answers.fingerprint("/v1/chat/completions", "application/json", b"{}", "m", "b", {})
    for name in answers.DECIDING_HEADERS:
        assert answers.fingerprint("/v1/chat/completions", "application/json", b"{}", "m", "b", {name: "x"}) != plain, name
    assert answers.fingerprint("/v1/chat/completions", "application/json", b"{}", "m", "b", {"user-agent": "x"}) == plain


def test_what_the_answer_said_of_itself_is_given_again_with_it(tmp_path):
    cache = answers.AnswerCache(tmp_path / "kept")
    at = answers.slot("gpma_k", "talk", b"d" * 32)
    cache.put(at, answers.Kept(b"{}", {"content-type": "application/json", "x-gpm-dropped": "temperature",
                                        "x-gpm-translated": "/v1/predict -> /v1/chat/completions",
                                        "set-cookie": "never kept", "x-gpm-cost-usd": "1.0"}, "m", "box", "cls"))
    assert cache.get(at, 60).headers == {"content-type": "application/json", "x-gpm-dropped": "temperature",
                                         "x-gpm-translated": "/v1/predict -> /v1/chat/completions"}


def test_an_answer_that_is_not_a_200_is_never_kept(tmp_path):
    from starlette.responses import JSONResponse

    with caching(tmp_path) as pool, pool.client() as client:
        fake = pool.engines["box-1"].fake
        usual = fake._use
        fake._use = lambda model: JSONResponse({"error": "the engine refused"}, status_code=400)
        refused = embed(client)
        assert refused.status_code >= 400
        fake._use = usual
        time.sleep(0.3)
        assert not [f for f in (tmp_path / "kept").rglob("*") if f.is_file()]
        assert embed(client).headers["X-GPM-Cache"] == "miss"


def test_turned_off_what_was_kept_is_removed(tmp_path):
    with caching(tmp_path) as pool, pool.client() as client:
        embed(client)
        settle(pool, tmp_path, 1)
    off = pool_harness([EngineSpec(id="box-1", resident={MODEL}, kind="local", workers=2)], model_set=[MODEL],
                       pool_settings={"answer_cache": {"enabled": False, "directory": str(tmp_path / "kept")}})
    with off as pool, pool.client() as client:
        assert "X-GPM-Cache" not in embed(client).headers
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and [f for f in (tmp_path / "kept").rglob("*") if f.is_file()]:
            time.sleep(0.05)
        assert not [f for f in (tmp_path / "kept").rglob("*") if f.is_file()]


def test_a_body_no_digest_can_be_made_of_fails_no_request(tmp_path):
    """Found in the SDK's review: a lone surrogate in a JSON body raised in the fingerprint, and a
    request that would have been answered got a 500."""
    assert answers.fingerprint("/v1/embeddings", "application/json", json.dumps({"input": "\ud83d"}).encode(), "m", "b") is not None
    deep = b'{"input":' + b"[" * 100_000 + b"]" * 100_000 + b"}"
    assert answers.fingerprint("/v1/embeddings", "application/json", deep, "m", "b") is None
    with caching(tmp_path) as pool, pool.client() as client:
        lone = client.post("/v1/embeddings", content=json.dumps({"model": MODEL, "input": "\ud83d"}),
                           headers={"X-GPM-Session": "talk-a", "content-type": "application/json"})
        assert lone.status_code == 200, lone.text
