"""A picture's foreground cut out on the pool's own machines (D386).

Against the real router, control API and the agent's real PyTorch server, run here on loopback with
a cutout build loaded as `test_cutout_engine`'s stand-in network. No PyTorch, no model, no
download.
"""

from __future__ import annotations

import asyncio
import io
import json
import time

import httpx
import pytest
from fakes.harness import APP_KEY, EngineSpec, ServerHandle, pool_harness
from fakes.serving import serve_in_thread
from gpm_agent import pytorch_server
from gpm_server.supervisor.control import create_control_app
from gpm_server.workload_store import Workload, WorkloadStore
from PIL import Image
from test_cutout_engine import Network, cutout_entry, picture
from test_sound_engine import SoundRuntime

GB = 10**9
COMMIT = "0123456789abcdef0123456789abcdef01234567"
ADMIN_KEY = "gpmx_cutout_admin"
CUTTER = {"tag": "cutter", "engine": "pytorch", "task": "image-matting", "dtype": "float32",
          "weights": {"hub": "owner/cutter", "revision": COMMIT}}
ON = {"enabled": True, "shared": True}


class CuttingAgent:
    """The host's agent, as the supervisor reads it: a PyTorch server holding the cutout build."""

    def __init__(self):
        self.transport = httpx.MockTransport(self.answer)

    def answer(self, request):
        if request.url.path.endswith("/facts"):
            return httpx.Response(200, json={"agent": {"version": "t", "protocol": "1"}, "os": "Darwin", "arch": "arm64",
                                             "capabilities": [], "engine": {"name": "pytorch", "answers": True}})
        return httpx.Response(200, json={"engine_answers": True, "surplus": [],
                                         "models": [{"tag": "cutter", "on_disk": True, "loaded": True}]})


class Machine:
    """The agent's own PyTorch server, serving one cutout build on loopback."""

    def __init__(self):
        self.loaded = []

        def load(entry, runtime):
            network = Network()
            self.loaded.append(network)
            return network

        self.server = pytorch_server.Server(None, runtime=SoundRuntime(), loader=load, available=lambda: 40 * GB,
                                            total=lambda: 48 * GB, settle_s=0.0)
        self.server.apply_plan(json.dumps({"reserve_bytes": 8 * GB, "builds": {"cutter": cutout_entry()}}).encode())
        self.http = pytorch_server.serve(self.server, 0)
        serve_in_thread(self.http)
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"

    @property
    def network(self):
        return self.loaded[-1]

    def stop(self):
        self.http.shutdown()
        self.http.server_close()


def a_pool(machine, cutouts=None, delivery=None, answer_cache=None):
    speaker = {"tag": "speaker", "engine": "pytorch", "task": "text-to-speech", "dtype": "float32",
               "weights": {"hub": "owner/speech-model", "revision": COMMIT}}
    return pool_harness(
        [EngineSpec(id="mac", resident={"cutter"}, engine="pytorch")],
        model_set=["cut", "voice"], catalog={"cut": {"variants": [CUTTER]}, "voice": {"variants": [speaker]}},
        pool_settings={"models_per_host": "declared", **({"cutouts": cutouts} if cutouts else {}),
                       **({"delivery": delivery} if delivery else {}),
                       **({"answer_cache": answer_cache} if answer_cache else {})},
        host_overrides={"mac": {"models": ["cut", "voice"],
                                "agent": {"url": "http://127.0.0.1:8099", "bearer_env": "CUTOUT_AGENT_KEY"},
                                "transport": {"type": "http", "base_url": machine.url}}},
        extra_config={"auth": {"app_keys": [APP_KEY], "admin_keys": [ADMIN_KEY]}},
    )


@pytest.fixture
def pool(request, monkeypatch):
    monkeypatch.setenv("CUTOUT_AGENT_KEY", "test-agent-key")
    settings = getattr(request, "param", {"cutouts": ON})
    machine = Machine()
    with a_pool(machine, **settings) as harness:
        harness.machine = machine
        server = ServerHandle(create_control_app(harness.supervisor, harness.config), harness.loop)
        harness.control_url = server.base_url
        harness.supervisor._agent_transport = CuttingAgent().transport
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            harness.reprobe()
            rows = {r["host_id"]: dict(r) for r in harness.database.query("SELECT host_id, state FROM hosts")}
            if rows.get("mac", {}).get("state") == "ready":
                break
            time.sleep(0.1)
        else:
            raise AssertionError(f"mac never ready: {rows}")
        try:
            yield harness
        finally:
            server.stop()
            machine.stop()


def cut(pool, image=None, key=APP_KEY, prefix="", headers=None, files=None, **fields):
    data = {"model": "cut", **fields}
    sent = files if files is not None else {"image": ("photo.png", image if image is not None else picture())}
    return httpx.post(f"{pool.url}{prefix}/v1/images/cutout", data=data, files=sent, timeout=30,
                      headers={"Authorization": f"Bearer {key}", **(headers or {})})


def opened(answer):
    return Image.open(io.BytesIO(answer.content), formats=["PNG"])


# --- the pool's cutout form, answered by translation ---


def test_a_picture_is_cut_out_by_the_pools_own_build_and_said_in_headers(pool):
    answered = cut(pool, picture(40, 30))
    assert answered.status_code == 200, answered.text
    assert answered.headers["content-type"] == "image/png"
    assert answered.headers["x-gpm-translated"] == "/v1/cutout -> /v1/images/cutout"
    assert answered.headers["x-gpm-host"] == "mac" and "x-gpm-cost-usd" not in answered.headers
    assert answered.headers["x-gpm-width"] == "40" and answered.headers["x-gpm-height"] == "30"
    made = opened(answered)
    assert made.mode == "RGBA" and made.size == (40, 30)
    assert made.getpixel((5, 5))[3] == 255 and made.getpixel((35, 5))[3] == 0
    assert pool.machine.network.seen[-1] == (40, 30)


def test_a_large_answer_is_translated_off_the_routers_event_loop(pool, monkeypatch):
    import asyncio

    from gpm_server.router import app as router_app

    carried = []
    to_thread = asyncio.to_thread

    async def spied(function, *args, **kwargs):
        carried.append(getattr(function, "__name__", ""))
        return await to_thread(function, *args, **kwargs)

    monkeypatch.setattr(router_app, "_READ_OFF_LOOP_BYTES", 0)
    monkeypatch.setattr(asyncio, "to_thread", spied)
    answered = cut(pool, picture(40, 30))
    assert answered.status_code == 200, answered.text
    assert opened(answered).size == (40, 30)
    assert "response" in carried, "the translation's reading of the answer ran in a worker thread"


def test_the_mask_alone_is_answered_as_one_channel(pool):
    answered = cut(pool, picture(33, 21, format="JPEG"), output="mask", headers={"X-GPM-Tag": "shop=1"})
    assert answered.status_code == 200, answered.text
    made = opened(answered)
    assert made.mode == "L" and made.size == (33, 21)


def gif():
    out = io.BytesIO()
    Image.new("RGB", (10, 10)).save(out, format="GIF")
    return out.getvalue()


@pytest.mark.parametrize(("image", "fields", "field"), [
    (b"not a picture at all", {}, "image"),
    ("gif", {}, "image"),
    ("long", {}, "image"),
    ("ok", {"output": "alpha"}, "output"),
    ("ok", {"prompt": "the cat"}, "prompt"),
    ("ok", {"stream": "true"}, "stream"),
])
def test_a_form_past_its_bounds_is_refused_by_name_before_any_host(pool, image, fields, field):
    sent = {"ok": picture(), "gif": gif(), "long": picture(90, 10)}.get(image, image)
    before = len(pool.machine.network.seen)
    refused = cut(pool, sent, **fields)
    assert refused.status_code == 400 and refused.json()["reason"] == "invalid_field", refused.text
    assert f"`{field}`" in refused.json()["detail"]
    assert len(pool.machine.network.seen) == before


def test_a_picture_sent_as_text_not_as_a_file_is_refused(pool):
    linked = httpx.post(f"{pool.url}/v1/images/cutout", headers={"Authorization": f"Bearer {APP_KEY}"},
                        files={"model": (None, "cut"), "image": (None, "https://example.com/photo.png")}, timeout=30)
    assert linked.status_code == 400 and "`image`" in linked.json()["detail"], linked.text


def test_a_json_body_is_not_a_cutout(pool):
    refused = httpx.post(f"{pool.url}/v1/images/cutout", headers={"Authorization": f"Bearer {APP_KEY}"},
                         json={"model": "cut", "image": "iVBORw0KGgo="}, timeout=30)
    assert refused.status_code == 400, refused.text


@pytest.mark.parametrize("pool", [{"cutouts": {**ON, "max_pixels": 1000}}], indirect=True)
def test_a_picture_past_the_pools_most_pixels_is_refused_by_name(pool):
    refused = cut(pool, picture(40, 30))
    assert refused.status_code == 400 and refused.json()["reason"] == "invalid_field", refused.text
    assert "at most 1,000 pixels on this pool" in refused.json()["detail"]
    assert cut(pool, picture(30, 30)).status_code == 200


# --- the switch: off unless the operator turns it on ---


@pytest.mark.parametrize("pool", [{}], indirect=True)
def test_the_path_is_off_by_default_and_said_so_by_name(pool):
    refused = cut(pool)
    assert refused.status_code == 403 and refused.json()["reason"] == "cutouts_off", refused.text
    assert "pool.cutouts.enabled is off" in refused.json()["detail"]
    assert pool.machine.network.seen == [(1024, 1024)], "only the warm-up: nothing reached the build"
    from gpm_client import PoolClient, PoolRequestError

    with PoolClient(pool.url, api_key=APP_KEY) as client, pytest.raises(PoolRequestError) as refused_sdk:
        client.cutout(picture(), model="cut")
    assert refused_sdk.value.reason == "cutouts_off"


@pytest.mark.parametrize("pool", [{"cutouts": {"enabled": True}}], indirect=True)
def test_on_but_not_for_the_shared_keys_is_refused_for_them(pool):
    refused = cut(pool)
    assert refused.status_code == 403 and "pool.cutouts.shared" in refused.json()["detail"], refused.text


def workload(pool, name):
    store = WorkloadStore(pool.database)
    now = time.time()
    store.create(Workload(name=name, model="cut", builds={"cut": "cutter"}, latency_s=20, parallel=1,
                          kind="roi", lease_id=f"lease-{name}", state="serving", workers_per_host=1, hosts_at_start=1,
                          plan={"may_borrow": True}, created_at=now, updated_at=now))
    _, key = store.mint_key(name)
    pool.loop.run(pool.state.registry.refresh())
    return key


@pytest.mark.parametrize("pool", [{"cutouts": {"enabled": True, "workloads": ["shop"]}}], indirect=True)
def test_a_workload_named_may_and_another_may_not(pool):
    named = cut(pool, key=workload(pool, "shop"), prefix="/w/shop")
    # Past the switch and the picture's checks, on to the workload's own hosts, of which this pool has none.
    assert named.status_code == 503 and named.json()["reason"] == "workload_preparing", named.text
    other = cut(pool, key=workload(pool, "others"), prefix="/w/others")
    assert other.status_code == 403 and "pool.cutouts.workloads" in other.json()["detail"], other.text


# --- the cutout kind: its path alone ---


def test_a_cutout_build_is_never_asked_on_predict_nor_on_the_picture_paths(pool):
    predict = httpx.post(f"{pool.url}/v1/predict", headers={"Authorization": f"Bearer {APP_KEY}"}, timeout=30,
                         json={"model": "cut", "inputs": {"image": "iVBORw0KGgo="}})
    assert predict.status_code == 400 and predict.json()["reason"] == "kind_not_served", predict.text
    drawn = httpx.post(f"{pool.url}/v1/images/generations", headers={"Authorization": f"Bearer {APP_KEY}"},
                       json={"model": "cut", "prompt": "a cat"}, timeout=30)
    assert drawn.status_code == 400 and drawn.json()["reason"] == "kind_not_served", drawn.text


def test_a_speech_model_named_on_the_cutout_path_is_a_kind_it_does_not_serve(pool):
    refused = cut(pool, model="voice")
    assert refused.status_code == 400 and refused.json()["reason"] == "kind_not_served", refused.text


def test_a_model_the_catalog_does_not_hold_is_refused(pool):
    refused = cut(pool, model="owner/some-hub-model")
    assert refused.status_code == 404 and refused.json()["reason"] == "model_not_in_pool", refused.text
    assert len(pool.machine.network.seen) == 1, "only the warm-up"


def test_a_pool_with_no_cutout_build_refuses_the_path_as_a_kind_it_does_not_serve():
    with pool_harness([EngineSpec(id="h1", resident={"chatter:7b"})], model_set=["chatter"],
                      catalog={"chatter": {"variants": [{"tag": "chatter:7b"}]}},
                      pool_settings={"cutouts": ON}) as harness:
        refused = httpx.post(f"{harness.url}/v1/images/cutout", headers={"Authorization": f"Bearer {APP_KEY}"},
                             data={"model": "chatter"}, files={"image": ("a.png", picture())}, timeout=30)
        assert refused.status_code == 400 and refused.json()["reason"] == "kind_not_served", refused.text


def test_the_engine_takes_a_cutout_by_translation_to_its_own_path_and_says_its_kind():
    from gpm_server import translate
    from gpm_server.engines.trained import PytorchEngine

    engine = PytorchEngine()
    assert engine.translates("/v1/images/cutout") and "/v1/images/cutout" not in engine.inference_paths()
    assert engine.kind_of("/v1/images/cutout") == "cutout"
    made = engine.translation("/v1/images/cutout", "cutter", lenient=False, default_max_tokens=1, stream=False)
    assert isinstance(made, translate.CutoutTranslation) and made.target_path == "/v1/cutout"
    body = httpx.Request("POST", "http://x", data={"model": "cutter"}, files={"image": ("a.png", b"\x89PNGdata")})
    content_type, sent = body.headers["content-type"], body.read()
    with pytest.raises(ValueError, match="Content-Type"):
        made.request(sent)
    made.content_type = content_type
    assert json.loads(made.request(sent)) == {"model": "cutter", "inputs": {"image": "iVBOR2RhdGE=", "output": "rgba"}}
    assert made.media_type == "image/png"
    with pytest.raises(ValueError, match="another output"):
        made.response(b'{"outputs": {"image": "iVBORw0KGgo=", "format": "png", "output": "mask"}}')
    with pytest.raises(ValueError, match="not a PNG"):
        made.response(b'{"outputs": {"image": "AAAA", "format": "png", "output": "rgba"}}')
    assert made.response(b'{"outputs": {"image": "iVBORw0KGgo=", "format": "png", "output": "rgba", "width": 4, '
                         b'"height": 3}}') == b"\x89PNG\r\n\x1a\n"
    assert made.headers == {"X-GPM-Width": "4", "X-GPM-Height": "3"}


# --- nothing kept ---


@pytest.mark.parametrize("pool", [{"cutouts": ON, "answer_cache": {"enabled": True}}], indirect=True)
def test_a_cutout_is_never_kept_even_when_the_app_says_use(pool, tmp_path):
    pool.state.config.pool.answer_cache.directory = str(tmp_path / "kept")
    used = {"X-GPM-Session": "shop-a", "X-GPM-Cache": "use"}
    image = picture()
    first = cut(pool, image, headers=used)
    seen = len(pool.machine.network.seen)
    again = cut(pool, image, headers=used)
    assert first.status_code == again.status_code == 200, again.text
    assert "x-gpm-cache" not in again.headers and len(pool.machine.network.seen) == seen + 1, "cut out again"
    kept = tmp_path / "kept"
    assert not kept.exists() or not [p for p in kept.rglob("*") if p.is_file()], "nothing of it written"


@pytest.mark.parametrize("pool", [{"cutouts": ON, "delivery": {"max_picture_mb": 0.001, "max_buffer_mb": 0.001}}],
                         indirect=True)
def test_a_cutout_larger_than_the_pool_holds_whole_is_refused(pool):
    refused = cut(pool, picture(300, 300, colour=(1, 2, 3)))
    assert refused.status_code == 502 and refused.json()["reason"] == "answer_too_large", refused.text
    assert "the cut-out picture" in refused.json()["detail"]


# --- the SDK (both clients) ---


def test_the_sdk_cuts_a_picture_out_in_both_clients(pool):
    from gpm_client import AsyncPoolClient, PoolClient

    with PoolClient(pool.url, api_key=APP_KEY) as client:
        made = client.cutout(picture(40, 30), model="cut")
        mask = client.cutout(picture(40, 30), model="cut", output="mask")
        with pytest.raises(ValueError, match="output is one of"):
            client.cutout(picture(), model="cut", output="alpha")
        with pytest.raises(TypeError, match="bytes"):
            client.cutout("photo.png", model="cut")
    assert Image.open(io.BytesIO(made)).mode == "RGBA" and Image.open(io.BytesIO(mask)).mode == "L"

    async def asked():
        async with AsyncPoolClient(pool.url, api_key=APP_KEY) as client:
            return await client.cutout(picture(20, 10), model="cut", output="mask")

    assert Image.open(io.BytesIO(asyncio.run(asked()))).size == (20, 10)
