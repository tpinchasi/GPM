"""Voices an app registers once, with consent, to be spoken in (S24 stage 3, D253 to D255).

Against the real router and control API and a fake engine; no model, no download, no network
beyond loopback. What a voice is spoken by (stage 4) is not here: only the registry it looks a
voice up in.
"""

import base64
import io
import stat
import struct
import time
import wave

import httpx
import pytest
from fakes.harness import APP_KEY, EngineSpec, ServerHandle, pool_harness
from gpm_server import audio_header, voices
from gpm_server.keys import fingerprint
from gpm_server.supervisor.control import create_control_app
from gpm_server.workload_store import Workload, WorkloadStore

MODEL = "m1"
ADMIN_KEY = "gpmx_voices_admin"


def wav(seconds=8.0, rate=16_000, channels=1, bits=16):
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(bits // 8)
        file.setframerate(rate)
        # Not silence: a recognisable pattern, to look for on the disk.
        file.writeframes((b"VOICEPRINT" * (int(seconds * rate) * channels * bits // 8 // 10 + 1))
                         [: int(seconds * rate) * channels * bits // 8])
    return out.getvalue()


def flac(seconds=10.0, rate=24_000, channels=1, bits=16):
    total = int(seconds * rate)
    packed = (rate << 44) | ((channels - 1) << 41) | ((bits - 1) << 36) | total
    info = (4096).to_bytes(2, "big") * 2 + bytes(6) + packed.to_bytes(8, "big") + bytes(16)
    return b"fLaC" + bytes([0x80]) + len(info).to_bytes(3, "big") + info + b"\xff\xf8frames"


def mp3(seconds=10.0, tag=True):
    """MPEG-1 layer III frames at 128 kbit/s and 44.1 kHz, mono: 417 bytes and 1152 samples each."""
    frame = bytes([0xFF, 0xFB, 0x90, 0xC0]) + bytes(413)
    count = int(seconds * 44_100 / 1152)
    head = b"ID3\x04\x00\x00\x00\x00\x00\x0a" + bytes(10) if tag else b""
    return head + frame * count + (b"TAG" + bytes(125) if tag else b"")


def form(sample=None, name="Narrator", consent="true", transcript=None, extra=None):
    files = {"audio_sample": ("sample.wav", sample if sample is not None else wav(), "audio/wav")}
    data = {k: v for k, v in (("name", name), ("consent", consent), ("transcript", transcript)) if v is not None}
    data.update(extra or {})
    return {"files": files, "data": data}


@pytest.fixture
def pool(request):
    settings = getattr(request, "param", {"enabled": True, "shared": True})
    with pool_harness([EngineSpec(id="laptop", resident={MODEL}, workers=2)], model_set=[MODEL],
                      pool_settings={"voices": settings},
                      extra_config={"auth": {"app_keys": [APP_KEY], "admin_keys": [ADMIN_KEY]}}) as harness:
        server = ServerHandle(create_control_app(harness.supervisor, harness.config), harness.loop)
        harness.control_url = server.base_url
        try:
            yield harness
        finally:
            server.stop()


def control(pool, key=ADMIN_KEY):
    return httpx.Client(base_url=pool.control_url, headers={"Authorization": f"Bearer {key}"}, timeout=30)


def register(pool, key=APP_KEY, prefix="", **fields):
    with pool.client(key=key) as client:
        return client.post(f"{prefix}/v1/audio/voices", **form(**fields))


def named_key(pool, app):
    with control(pool) as admin:
        key = admin.post("/pool/apps", json={"app": app}).json()["connection"]["api_key"]
    pool.loop.run(pool.state.registry.refresh())
    return key


def add_workload(pool, name="narration", state="serving"):
    store = WorkloadStore(pool.database)
    now = time.time()
    store.create(Workload(name=name, model=MODEL, builds={MODEL: MODEL}, latency_s=20, parallel=1, kind="roi",
                          lease_id=f"lease-{name}", state=state, workers_per_host=1, hosts_at_start=1,
                          plan={"may_borrow": True}, created_at=now, updated_at=now))
    _, key = store.mint_key(name)
    pool.loop.run(pool.state.registry.refresh())
    return store, key


def store_of(pool):
    return pool.state.voices()


# --- registering ---


def test_a_voice_is_registered_once_with_consent_and_kept_sealed_under_the_key_that_registered_it(pool):
    sample = wav()
    made = register(pool, sample=sample, name="Grandma Ruth", transcript="Hello, this is my voice.")
    assert made.status_code == 200, made.text
    voice = made.json()
    assert voices.ID.fullmatch(voice["id"]) and voice["object"] == "audio.voice" and voice["name"] == "Grandma Ruth"
    assert voice["seconds"] == 8.0 and made.headers["X-GPM-Contract"]

    with pool.client() as client:
        listed = client.get("/v1/audio/voices").json()
    assert [(v["id"], v["name"]) for v in listed["data"]] == [(voice["id"], "Grandma Ruth")]

    # What is on the disk is the owner's alone, and says nothing: not the sample, its name or its transcript.
    (kept,) = [f for f in store_of(pool).own.iterdir()]
    sealed = kept.read_bytes()
    assert kept.name == voice["id"] and b"VOICEPRINT" not in sealed and b"RIFF" not in sealed
    assert b"Grandma" not in sealed and b"my voice" not in sealed
    assert stat.S_IMODE(kept.stat().st_mode) == 0o600 and stat.S_IMODE(kept.parent.stat().st_mode) == 0o700
    # Nor is the name in the database: the row holds who registered it and what it attested.
    (row,) = pool.database.query("SELECT * FROM voices")
    assert b"Grandma" not in bytes(row["name_sealed"]) and row["consent"] == "attested"
    assert row["key_hash"] == fingerprint(APP_KEY) and row["workload"] == "" and row["app"] == ""

    # The speech path (stage 4) opens it with the key that registered it — and with no other.
    opened = store_of(pool).open(APP_KEY, None, voice["id"])
    assert opened.sample == sample and opened.format == "wav" and opened.rate == 16_000
    assert opened.transcript == "Hello, this is my voice."
    assert store_of(pool).open("gpma_another_key", None, voice["id"]) is None
    # Told the id and holding the row, another key still derives another lock.
    pool.database.execute("UPDATE voices SET key_hash = ?", (fingerprint("gpma_another_key"),))
    assert store_of(pool).open("gpma_another_key", None, voice["id"]) is None


@pytest.mark.parametrize("pool", [{}], indirect=True)
def test_registering_is_off_unless_the_operator_turns_it_on(pool):
    refused = register(pool)
    assert refused.status_code == 403 and refused.json()["reason"] == "voices_off"
    assert not pool.database.query("SELECT 1 FROM voices")
    with pool.client() as client:
        assert client.get("/v1/audio/voices").json()["data"] == [], "listing its own is never off"


@pytest.mark.parametrize("pool", [{"enabled": True, "shared": False, "workloads": ["narration"]}], indirect=True)
def test_it_is_turned_on_per_workload(pool):
    assert register(pool).json()["reason"] == "voices_off", "the shared workload was not named"
    _, key = add_workload(pool, "narration")
    _, other = add_workload(pool, "research")
    made = register(pool, key=key, prefix="/w/narration")
    assert made.status_code == 200, made.text
    assert register(pool, key=other).json()["reason"] == "voices_off"
    assert register(pool, key=other, prefix="/w/narration").json()["reason"] == "wrong_workload"
    (row,) = pool.database.query("SELECT workload, app FROM voices")
    assert (row["workload"], row["app"]) == ("narration", "")
    # A workload's voice is its key's: the shared app key does not see it.
    with pool.client() as client:
        assert client.get("/v1/audio/voices").json()["data"] == []
    with pool.client(key=key) as client:
        assert len(client.get("/w/narration/v1/audio/voices").json()["data"]) == 1


@pytest.mark.parametrize("fields, status, reason", [
    ({"consent": None}, 400, "consent_required"),
    ({"consent": "false"}, 400, "consent_required"),
    ({"consent": "yes"}, 400, "consent_required"),
    ({"name": None}, 400, "invalid_field"),
    ({"name": "x" * 65}, 400, "invalid_field"),
    ({"name": "two\nlines"}, 400, "invalid_field"),
    ({"name": "two\u2028lines"}, 400, "invalid_field"),
    ({"name": "\u202eright to left"}, 400, "invalid_field"),
    ({"transcript": "y" * 2001}, 400, "invalid_field"),
    ({"extra": {"voice_url": "https://example.invalid/a.wav"}}, 400, "unknown_field"),
    ({"sample": wav(seconds=3)}, 400, "sample_length"),
    ({"sample": wav(seconds=61)}, 400, "sample_length"),
    ({"sample": wav(rate=96_000, seconds=6)}, 400, "bad_audio"),
    ({"sample": b"OggS" + bytes(2000)}, 400, "bad_audio"),
    ({"sample": wav()[:-100]}, 400, "bad_audio"),
])
def test_what_a_registration_may_not_be_is_refused_by_name(pool, fields, status, reason):
    refused = register(pool, **fields)
    assert refused.status_code == status and refused.json()["reason"] == reason, refused.text
    assert "example.invalid" not in refused.text
    assert not pool.database.query("SELECT 1 FROM voices") and not store_of(pool).own.exists()


def test_a_sample_sent_as_text_or_over_its_size_is_refused(pool):
    with pool.client() as client:
        as_text = client.post("/v1/audio/voices", data={"name": "n", "consent": "true"},
                              files={"audio_sample": (None, "RIFF")})
        not_a_form = client.post("/v1/audio/voices", data={"name": "n", "consent": "true", "audio_sample": "RIFF"})
    assert not_a_form.status_code == 400 and not_a_form.json()["reason"] == "bad_upload"
    assert as_text.status_code == 400 and as_text.json()["reason"] == "sample_missing"
    pool.state.config.pool.voices.max_sample_mb = 0.1
    too_large = register(pool)
    assert too_large.status_code == 413 and too_large.json()["reason"] == "sample_too_large"


def test_flac_and_mp3_samples_are_read_from_their_headers(pool):
    for sample, kind in ((flac(), "flac"), (mp3(), "mp3")):
        made = register(pool, sample=sample)
        assert made.status_code == 200, made.text
        assert store_of(pool).open(APP_KEY, None, made.json()["id"]).format == kind


def test_keys_that_register_nothing_are_refused(pool):
    assert register(pool, key="gpma_not_a_key").status_code == 401
    with pool.client(key=None) as client:
        assert client.post("/v1/audio/voices", **form()).status_code == 401
        assert client.get("/v1/audio/voices").status_code == 401
    # The admin key reaches the control API only: the router knows no such key.
    assert register(pool, key=ADMIN_KEY).status_code == 401


# --- caps: a full store refuses, and never evicts ---


@pytest.mark.parametrize("pool", [{"enabled": True, "shared": True, "max_per_app": 2}], indirect=True)
def test_each_app_has_a_cap_on_its_voices_and_nothing_is_evicted_for_another(pool):
    first, second = register(pool).json()["id"], register(pool).json()["id"]
    third = register(pool)
    assert third.status_code == 507 and third.json()["reason"] == "app_voices_full"
    # Another app on the same pool has caps of its own.
    shop = named_key(pool, "shop")
    assert register(pool, key=shop).status_code == 200
    with pool.client() as client:
        assert {v["id"] for v in client.get("/v1/audio/voices").json()["data"]} == {first, second}, "nothing evicted"
        assert client.delete(f"/v1/audio/voices/{first}").status_code == 200
    assert register(pool).status_code == 200, "deleting one makes room for another"


def test_registrations_at_once_never_both_pass_a_cap(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from gpm_server.config import VoicesConfig
    from gpm_server.db import Database

    database = Database(tmp_path / "pool.sqlite3")
    store = voices.VoiceStore(database, tmp_path / "voices")
    settings = VoicesConfig(enabled=True, max_per_app=3)
    registration = voices.read_form(*_encoded(form()), most_bytes=10_000_000)

    def one(_):
        try:
            return store.register("gpma_concurrent", None, None, registration, settings)["id"]
        except voices.VoiceRefused as refused:
            return refused.reason

    with ThreadPoolExecutor(8) as threads:
        results = list(threads.map(one, range(8)))
    assert sum(voices.ID.fullmatch(r) is not None for r in results) == 3
    assert results.count("app_voices_full") == 5 and len(list(store.own.iterdir())) == 3
    database.close()


def _encoded(fields):
    request = httpx.Request("POST", "http://pool.invalid/v1/audio/voices", **fields)
    return request.headers["content-type"], request.read()


@pytest.mark.parametrize("pool", [{"enabled": True, "shared": True, "max_mb_per_app": 0.5}], indirect=True)
def test_each_app_has_a_cap_on_the_bytes_its_voices_take(pool):
    assert register(pool, sample=wav(seconds=10)).status_code == 200  # 320 kB
    refused = register(pool, sample=wav(seconds=10))
    assert refused.status_code == 507 and refused.json()["reason"] == "app_voices_full"


@pytest.mark.parametrize("pool", [{"enabled": True, "shared": True, "max_mb": 0.5}], indirect=True)
def test_a_full_store_refuses_507_and_never_evicts(pool):
    kept = register(pool, sample=wav(seconds=10)).json()["id"]
    refused = register(pool, key=named_key(pool, "shop"), sample=wav(seconds=10))
    assert refused.status_code == 507 and refused.json()["reason"] == "store_full"
    assert store_of(pool).open(APP_KEY, None, kept) is not None


def test_a_sample_that_cannot_be_written_leaves_no_voice_and_no_attestation(pool, tmp_path):
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("a file where the store's folder would be")
    pool.state.config.pool.voices.directory = str(blocked)
    refused = register(pool)
    assert refused.status_code == 507 and refused.json()["reason"] == "store_unwritable"
    assert not pool.database.query("SELECT 1 FROM voices")


# --- deletion, by the app and by the operator ---


def test_an_app_deletes_its_own_voice_and_only_its_own_and_the_attestation_outlives_it(pool):
    voice = register(pool).json()["id"]
    shop = named_key(pool, "shop")
    with pool.client(key=shop) as client:
        assert client.delete(f"/v1/audio/voices/{voice}").status_code == 404, "another key's voice is not found"
    with pool.client() as client:
        assert client.delete("/v1/audio/voices/voice_nothing").status_code == 404
        gone = client.delete(f"/v1/audio/voices/{voice}")
        assert gone.status_code == 200 and gone.json() == {"id": voice, "object": "audio.voice.deleted", "deleted": True}
        assert client.get("/v1/audio/voices").json()["data"] == []
        assert client.delete(f"/v1/audio/voices/{voice}").status_code == 404
    assert list(store_of(pool).own.iterdir()) == [] and store_of(pool).open(APP_KEY, None, voice) is None
    (row,) = pool.database.query("SELECT * FROM voices")
    assert row["deleted_why"] == "app" and row["deleted_at"] and row["name_sealed"] is None
    with control(pool) as admin:
        assert admin.get("/pool/voices").json()["voices"] == []
        (history,) = admin.get("/pool/voices", params={"include_deleted": True}).json()["voices"]
    assert history["id"] == voice and history["consent"] == "attested" and history["deleted_why"] == "app"


@pytest.mark.parametrize("pool", [{}], indirect=True)
def test_an_app_deletes_its_voices_even_once_registering_is_turned_off(pool):
    pool.state.config.pool.voices.enabled, pool.state.config.pool.voices.shared = True, True
    voice = register(pool).json()["id"]
    pool.state.config.pool.voices.enabled = False
    with pool.client() as client:
        assert [v["id"] for v in client.get("/v1/audio/voices").json()["data"]] == [voice]
        assert client.delete(f"/v1/audio/voices/{voice}").status_code == 200


def test_the_operator_lists_voices_by_app_size_and_date_never_content_and_removes_them(pool):
    shop = named_key(pool, "shop")
    mine = register(pool, name="Grandma Ruth").json()["id"]
    theirs = register(pool, key=shop, name="Shopkeeper").json()["id"]
    with control(pool) as admin:
        listed = admin.get("/pool/voices").json()
        text = str(listed)
        assert "Grandma" not in text and "Shopkeeper" not in text and fingerprint(APP_KEY) not in text
        assert {(v["id"], v["app"]) for v in listed["voices"]} == {(mine, None), (theirs, "shop")}
        assert all(v["bytes"] > 0 and v["seconds"] == 8.0 and v["created_at"] for v in listed["voices"])
        assert listed["usage"]["voices"] == 2 and listed["settings"]["enabled"] is True
        assert admin.delete(f"/pool/voices/{theirs}").json() == {"id": theirs, "removed": True}
        assert admin.delete(f"/pool/voices/{theirs}").status_code == 404
        assert [v["id"] for v in admin.get("/pool/voices").json()["voices"]] == [mine]
    with pool.client(key=shop) as client:
        assert client.get("/v1/audio/voices").json()["data"] == []
    # An app's key reaches none of it.
    with control(pool, key=APP_KEY) as client:
        assert client.get("/pool/voices").status_code == 403
        assert client.delete(f"/pool/voices/{mine}").status_code == 403


# --- a key that reaches nothing takes its voices with it ---


def test_revoking_a_named_key_deletes_its_voices_at_once(pool):
    shop = named_key(pool, "shop")
    voice = register(pool, key=shop).json()["id"]
    mine = register(pool).json()["id"]
    with control(pool) as admin:
        assert admin.delete("/pool/apps/shop").json()["voices_removed"] == 1
    (row,) = pool.database.query("SELECT deleted_why FROM voices WHERE voice_id = ?", (voice,))
    assert row["deleted_why"] == "key_revoked"
    assert [f.name for f in store_of(pool).own.iterdir()] == [mine], "another key's voice is untouched"


def test_a_rotated_app_key_finds_nothing_the_old_one_registered(pool):
    old = named_key(pool, "shop")
    voice = register(pool, key=old).json()["id"]
    new = named_key(pool, "shop")
    with pool.client(key=new) as client:
        assert client.get("/v1/audio/voices").json()["data"] == []
    assert store_of(pool).open(new, None, voice) is None, "sealed under the old key: the new one cannot open it"
    assert store_of(pool).open(old, None, voice) is not None, "while the old key is valid, it still does"


@pytest.mark.parametrize("pool", [{"enabled": True, "shared": True, "workloads": ["narration"]}], indirect=True)
def test_the_supervisor_removes_the_voices_of_a_workload_that_ended_at_once(pool):
    workloads, key = add_workload(pool, "narration")
    ended = register(pool, key=key).json()["id"]
    kept = register(pool).json()["id"]
    assert pool.supervisor.forget_unreached_voices() == []
    workloads.set_state("narration", "ended")
    assert pool.supervisor.forget_unreached_voices() == [ended], "the database says it is gone: no grace"
    assert [f.name for f in store_of(pool).own.iterdir()] == [kept]
    (row,) = pool.database.query("SELECT deleted_why FROM voices WHERE voice_id = ?", (ended,))
    assert row["deleted_why"] == "key_revoked"
    events = pool.database.query("SELECT kind FROM events WHERE kind = 'voices_removed'")
    assert len(events) == 1


def test_a_rotated_workload_keys_voices_go_when_its_old_key_does(pool):
    pool.state.config.pool.voices.workloads = ["narration"]
    workloads, old = add_workload(pool, "narration")
    voice = register(pool, key=old).json()["id"]
    workloads.rotate_key("narration", grace_s=3600)
    assert pool.supervisor.forget_unreached_voices() == [], "the old key is valid for its grace"
    workloads.expire_keys("narration")
    workloads.mint_key("narration")
    assert pool.supervisor.forget_unreached_voices() == [voice]


def test_a_key_of_the_pools_file_must_reach_nothing_for_a_while_before_its_voices_go(tmp_path):
    """Nothing in the database says a key of the pool's file or environment was revoked: the router
    may read the file a moment before the supervisor, or catch it being rewritten. Its voices go
    only once it has been found reaching nothing, sweep after sweep, for the grace."""
    from gpm_server.config import VoicesConfig
    from gpm_server.db import Database

    now = [1_000_000.0]
    database = Database(tmp_path / "pool.sqlite3")
    store = voices.VoiceStore(database, tmp_path / "voices", clock=lambda: now[0])
    registration = voices.read_form(*_encoded(form()), most_bytes=10_000_000)
    voice = store.register("gpma_from_the_file", None, None, registration, VoicesConfig(enabled=True, shared=True))["id"]
    others = {fingerprint("gpma_someone_else")}
    assert store.forget_unreached(others, set()) == [], "found missing once: marked"
    now[0] += voices.GRACE_S - 1
    assert store.forget_unreached(others, set()) == []
    assert store.forget_unreached(others | {fingerprint("gpma_from_the_file")}, set()) == [], "found again"
    now[0] += voices.GRACE_S
    assert store.forget_unreached(others, set()) == [], "the mark was cleared: marked anew"
    now[0] += voices.GRACE_S
    assert store.forget_unreached(others, set()) == [voice]
    database.close()


def test_a_key_store_that_cannot_be_read_removes_nothing(pool, monkeypatch):
    register(pool)
    monkeypatch.setattr(voices, "GRACE_S", 0.0)

    def broken(*_):
        raise OSError("unreadable")

    monkeypatch.setattr(voices, "reaching_keys", broken)
    assert pool.supervisor.forget_unreached_voices() == []
    assert store_of(pool).forget_unreached(set(), set()) == [], "no key at all is a failed read"
    assert len(pool.database.query("SELECT 1 FROM voices WHERE deleted_at IS NULL")) == 1


def test_a_row_whose_file_was_never_written_is_marked_not_kept(pool, monkeypatch):
    voice = register(pool).json()["id"]
    (store_of(pool).own / voice).unlink()  # as if the process stopped between the row and the file
    assert store_of(pool).sweep() == 0
    assert pool.database.query("SELECT deleted_at FROM voices")[0]["deleted_at"] is None, "within the grace"
    monkeypatch.setattr(voices, "GRACE_S", 0.0)
    store_of(pool).sweep()
    (row,) = pool.database.query("SELECT deleted_why FROM voices")
    assert row["deleted_why"] == "not_kept"


@pytest.mark.parametrize("pool", [{"enabled": True, "shared": True, "max_registrations_per_day": 2}], indirect=True)
def test_registering_and_deleting_in_a_loop_is_bounded_per_day(pool):
    with pool.client() as client:
        for _ in range(2):
            made = register(pool).json()["id"]
            assert client.delete(f"/v1/audio/voices/{made}").status_code == 200
    refused = register(pool)
    assert refused.status_code == 429 and refused.json()["reason"] == "registrations_per_day"


# --- a sample sent with a speech request instead: counted, never kept (D319) ---


def test_samples_sent_with_speech_are_off_unless_turned_on_apart_from_registering():
    from gpm_server.config import VoicesConfig

    assert VoicesConfig().inline_samples is False and VoicesConfig().max_inline_per_day == 500
    assert not VoicesConfig(enabled=True, shared=True).allows_inline(None), "registering on is not enough"
    assert VoicesConfig(enabled=True, shared=True, inline_samples=True).allows_inline(None)
    # Its own switch: no registering needed, and none allowed by it.
    alone = VoicesConfig(enabled=False, shared=True, inline_samples=True)
    assert alone.allows_inline(None) and not alone.allows(None)
    # Scoped as registering is, by `shared` and `workloads`.
    scoped = VoicesConfig(workloads=["narration"], inline_samples=True)
    assert scoped.allows_inline("narration") and not scoped.allows_inline("other") and not scoped.allows_inline(None)
    # A refusal names the setting that keeps it off.
    assert VoicesConfig(enabled=True, shared=True).why_off(None, inline=True) == "pool.voices.inline_samples is off"
    assert alone.why_off(None) == "pool.voices.enabled is off"
    assert scoped.why_off(None, inline=True) == \
        "pool.voices.inline_samples is on, but pool.voices.shared does not name this key's workload"
    assert scoped.why_off("other", inline=True).endswith("pool.voices.workloads does not name this key's workload")


def test_a_sample_sent_with_speech_is_read_as_a_registration_is_and_named_by_no_id():
    sample = wav()
    opened = voices.read_inline({"audio_sample": base64.b64encode(sample).decode(), "consent": True,
                                 "transcript": "  Hello.  "}, most_bytes=10_000_000)
    assert opened.voice_id is None and opened.sample == sample and opened.transcript == "Hello."
    assert (opened.format, opened.seconds, opened.rate, opened.channels) == ("wav", 8.0, 16_000, 1)
    for kind, data in (("flac", flac()), ("mp3", mp3())):
        assert voices.read_inline({"audio_sample": base64.b64encode(data).decode(), "consent": True},
                                  most_bytes=10_000_000).format == kind
    # Its size is known from its length, before anything is decoded.
    with pytest.raises(voices.VoiceRefused) as refused:
        voices.read_inline({"audio_sample": "A" * 4_000_000, "consent": True}, most_bytes=1_000_000)
    assert refused.value.status == 413 and refused.value.reason == "sample_too_large"


def test_samples_sent_with_speech_are_counted_by_app_and_day_never_both_past_the_cap(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from gpm_server.db import Database

    now = [time.time()]
    # Four connections to one file, as the router's processes would hold: the cap holds across them.
    databases = [Database(tmp_path / "pool.sqlite3") for _ in range(4)]
    stores = [voices.VoiceStore(database, tmp_path / "voices", clock=lambda: now[0]) for database in databases]

    def one(n):
        try:
            return stores[n % 4].count_inline(None, "shop", 3)
        except voices.VoiceRefused as refused:
            return refused.reason

    def day(ago=0):
        return time.strftime("%Y-%m-%d", time.gmtime(now[0] - ago * 86_400))

    with ThreadPoolExecutor(8) as threads:
        results = list(threads.map(one, range(8)))
    assert results.count(day()) == 3 and results.count("inline_samples_per_day") == 5
    store = stores[0]
    store.count_inline("narration", None, 3)
    store.count_inline(None, None, 3)
    assert store.inline_today() == [{"workload": None, "app": None, "requests": 1},
                                    {"workload": None, "app": "shop", "requests": 3},
                                    {"workload": "narration", "app": None, "requests": 1}], "each app its own"
    # A count given back — a request no engine was asked to speak — makes room for one more.
    store.uncount_inline(None, "shop", day())
    assert store.count_inline(None, "shop", 3) == day()
    with pytest.raises(voices.VoiceRefused):
        store.count_inline(None, "shop", 3)
    # A new UTC day starts afresh; the last `INLINE_DAYS_KEPT` days are kept, today's among them.
    now[0] += 86_400
    assert store.count_inline(None, "shop", 3) == day()
    now[0] += (voices.INLINE_DAYS_KEPT - 1) * 86_400
    store.prune_inline()
    assert {r["day"] for r in databases[0].query("SELECT day FROM inline_voice_days")} == {day(6)}
    store.count_inline(None, "shop", 3)
    assert {r["day"] for r in databases[0].query("SELECT day FROM inline_voice_days")} == {day(6), day()}
    now[0] += 86_400
    store.prune_inline()
    assert {r["day"] for r in databases[0].query("SELECT day FROM inline_voice_days")} == {day(1)}
    assert not store.own.exists(), "nothing written but counts"
    for database in databases:
        database.close()


def test_the_store_directory_is_an_absolute_path():
    from gpm_server.config import VoicesConfig

    with pytest.raises(ValueError):
        VoicesConfig(directory="relative/voices")
    assert VoicesConfig(directory="~/voices").directory == "~/voices"
    assert VoicesConfig().shared is False, "turning voices on for a workload never turns them on for every app key"


def test_the_sweep_removes_only_files_no_kept_voice_owns(pool):
    voice = register(pool).json()["id"]
    own = store_of(pool).own
    stray = own / ("voice_" + "a" * 32)
    stray.write_bytes(b"left from a removal that failed")
    unrelated = own / "README"
    unrelated.write_text("not the store's")
    half = own / f".voice_{'b' * 32}.123.deadbeef"
    half.write_bytes(b"half written just now")
    assert store_of(pool).sweep() == 1
    assert sorted(f.name for f in own.iterdir()) == sorted([voice, "README", half.name])


# --- the header reader ---


def test_the_header_reader_reads_length_rate_and_channels_without_decoding():
    assert audio_header.read(wav(seconds=6, rate=48_000, channels=2, bits=24)) == audio_header.AudioFacts("wav", 6.0, 48_000, 2)
    assert audio_header.read(flac(seconds=12.5)) == audio_header.AudioFacts("flac", 12.5, 24_000, 1)
    facts = audio_header.read(mp3(seconds=10))
    assert facts.format == "mp3" and facts.rate == 44_100 and facts.channels == 1 and abs(facts.seconds - 10) < 0.05
    assert abs(audio_header.read(mp3(seconds=10, tag=False)).seconds - 10) < 0.05


@pytest.mark.parametrize("data", [
    b"",
    b"RIFF\x00\x00\x00\x00WAVE",
    wav(channels=3),
    wav()[:44] + b"",  # its data chunk says more than follows
    b"RIFF" + bytes(4) + b"WAVE" + b"data" + struct.pack("<I", 4) + bytes(4),  # data before format
    flac(rate=0),
    flac(seconds=0),
    b"fLaC" + bytes([0x04]) + bytes(3) + bytes(40),  # no stream information first
    mp3()[:-200] + b"junk" + bytes(400),  # something other than frames among them
    bytes([0xFF, 0xFB, 0x00, 0xC0]) * 300,  # a free-format bitrate: no length to read
    b"ID3\x04\x00\x00\x80\x00\x00\x00",  # a malformed tag size
    wav()[:24] + bytes(8) + wav()[32:],  # a rate of nothing: its length cannot be divided out
    wav() + bytes(100_000),  # far more than its audio after its data chunk
    flac(seconds=6) + bytes(400_000),  # more bytes than its length could take uncompressed
])
def test_the_header_reader_refuses_what_it_cannot_read_plainly(data):
    with pytest.raises(audio_header.AudioRefused):
        audio_header.read(data)
