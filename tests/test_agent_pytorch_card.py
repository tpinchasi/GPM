"""The host agent's `pytorch` engine on Linux with an NVIDIA card (D2yy): the card the server is
pinned to — the first that its set runs on — and the cards it does not use, its memory as the
budget before the server runs, 1 GB a card as the reserve, the
card's budget taken from the server once it says it, and a bfloat16 build refused on a card below
compute capability 8.0 before anything of it is fetched.

No GPU, no network: the cards are what a stand-in `nvidia-smi` prints, the hub is the stand-in of
`test_agent_pytorch.py`, and a Mac is still read as one.
"""

from __future__ import annotations

import httpx
import pytest
import test_agent_pytorch as agent
from gpm_agent import modelhub, pytorch_engine, pytorch_install
from gpm_agent.facts import NVIDIA_CARDS, NVIDIA_DETAILS, Probes
from gpm_agent.pytorch_engine import PytorchFacts, checked_spec, directory_name

GB = 10**9
MIB = 1024 * 1024
TAG = agent.TAG
SPEC = agent.SPEC
BFLOAT16 = {**SPEC, "dtype": "bfloat16"}


@pytest.fixture(autouse=True)
def the_hub(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://hub.example")


def a_linux_machine(*cards, asked=None, processor="x86_64"):
    """A Linux machine of `processor` whose `nvidia-smi` lists `cards` — (name, MiB, capability)
    each — or does not answer where none are given as None; every command asked is kept in `asked`."""

    def run(argv):
        if asked is not None:
            asked.append(list(argv))
        if cards == (None,):
            return None
        if list(argv) == NVIDIA_CARDS:
            return "".join(f"{name}, {mib}\n" for name, mib, _ in cards)
        if list(argv) == NVIDIA_DETAILS:
            return "".join(f"{capability}, 580.95.05\n" for _, _, capability in cards)
        return None

    return Probes(system=lambda: "Linux", run=run, machine=lambda: processor,
                  read=lambda path: "MemTotal: 65536000 kB\nMemAvailable: 50000000 kB\n" if path == "/proc/meminfo" else None)


RTX_3090 = ("NVIDIA GeForce RTX 3090", 24576, "8.6")
T4 = ("Tesla T4", 15360, "7.5")
L4 = ("NVIDIA L4", 23034, "8.9")
K620 = ("Quadro K620", 2048, "5.0")


def card_engine(tmp_path, *cards, spec=SPEC, environ=None, hub=None, processor="x86_64", **settings) -> PytorchFacts:
    engine = PytorchFacts(agent.settings_for(tmp_path, **settings), hub_transport=(hub or agent.Hub()).transport(),
                          probes=a_linux_machine(*cards, processor=processor), environ=environ or {})
    engine.set_specs({TAG: checked_spec(TAG, spec)})
    return engine


# --- the card the server runs on ---


#: (the owner's CUDA_VISIBLE_DEVICES, the card the server runs on, whether the agent pins it there).
#: Named otherwise than by number — a UUID, or what CUDA reads as no card — the owner's setting
#: stands: every card is looked at and the server is not pinned.
@pytest.mark.parametrize(("visible", "chosen", "pinned"), [
    (None, 0, True), ("", 0, True), ("  ", 0, True),
    ("1", 1, True), ("2,1", 1, True), ("1,0", 0, True), (" 2 , 1 ", 1, True),
    ("7", None, False), ("1,7", 1, True),
    ("GPU-0b5e2a8c-0000-0000-0000-000000000000", 0, False),
    ("1,GPU-0b5e2a8c-0000-0000-0000-000000000000,0", 1, True),  # read as CUDA reads it: up to the first not a number
    ("-1", 0, False), ("1;0", 0, False), ("０", 0, False),
])
def test_the_server_runs_on_the_first_card_by_pci_order_of_those_the_owner_leaves_visible(visible, chosen, pinned):
    cards = [{"name": name, "compute_capability": "8.6", "driver": "580.95.05"} for name in ("a", "b", "c")]
    found = pytorch_install.choose_card(cards, visible, floor=(7, 5))
    assert (found.card, found.pinned) == (chosen, pinned)
    if found.card is not None:
        assert found.listed == cards[found.card]
    assert found.pin() == ({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(chosen)} if pinned else {})
    assert pytorch_install.choose_card([], visible, floor=(7, 5)).reasons() == ["no NVIDIA card"]
    assert pytorch_install.choose_card(None, visible, floor=(7, 5)).reasons() == [
        "nvidia-smi does not answer here: no NVIDIA card, or no driver for one"]


def test_the_first_card_its_set_runs_on_is_used_and_each_other_said_with_why():
    """From review: one good card is enough — an old display card before it is passed over, not a
    reason to refuse the machine."""
    cards = [{"name": "Quadro K620", "compute_capability": "5.0", "driver": "580.95.05"},
             {"name": "Tesla T4", "compute_capability": "7.5", "driver": "575.51.03"},
             {"name": "NVIDIA L4", "compute_capability": "8.9", "driver": "580.95.05"},
             {"name": "NVIDIA L4", "compute_capability": "8.9", "driver": "580.95.05"},
             {"name": "NVIDIA A10", "compute_capability": "8.6", "driver": "580.95.05"}]
    found = pytorch_install.choose_card(cards, "0,1,2,3", floor=(7, 5), driver_floor="580.65.06")
    assert (found.card, found.pinned, found.reasons()) == (2, True, [])
    assert found.not_used == (
        (0, "Quadro K620", "compute capability 5.0, below 7.5: this PyTorch has no kernels for it"),
        (1, "Tesla T4", "driver 575.51.03, older than 580.65.06, which this PyTorch's CUDA needs"),
        (3, "NVIDIA L4", "card 2 is used: one card a machine for now"),
        (4, "NVIDIA A10", "hidden by CUDA_VISIBLE_DEVICES"))
    arm = pytorch_install.choose_card(cards[:2], None, floor=(8, 0), driver_floor="580.65.06")
    assert arm.card is None and arm.reasons() == [
        "no NVIDIA card here that this PyTorch runs on — Quadro K620 (card 0): compute capability 5.0, below 8.0: this "
        "PyTorch has no kernels for it; Tesla T4 (card 1): compute capability 7.5, below 8.0: this PyTorch has no "
        "kernels for it"]


async def test_the_agent_pins_the_server_past_an_old_card_and_says_it_is_not_used(tmp_path):
    engine = card_engine(tmp_path, K620, T4)
    assert engine._card() == (1, engine._cards()[1])
    async with agent.client(engine) as c:
        facts = await engine.describe(c)
    assert facts["card"] == 1 and facts["cards_not_used"] == [
        {"card": 0, "name": "Quadro K620", "why": "compute capability 5.0, below 7.5: this PyTorch has no kernels for it"}]
    assert facts["memory"]["budget_bytes"] == 15360 * MIB, "the T4's memory, not the K620's"


async def test_on_aarch64_the_agent_holds_a_card_to_its_sets_floor_of_8_0(tmp_path):
    """PyTorch's aarch64 wheels have no kernels below 8.0: a T4 there is never the server's card."""
    engine = card_engine(tmp_path, T4, processor="aarch64")
    assert engine._floors()[0] == (8, 0) and engine._card() is None
    async with agent.client(engine) as c:
        facts = await engine.describe(c)
    assert facts["card"] is None and facts["cards_not_used"][0]["why"].startswith("compute capability 7.5, below 8.0")
    assert card_engine(tmp_path, L4, processor="aarch64")._card()[0] == 0


def test_the_server_is_pinned_to_that_card_by_number(tmp_path, monkeypatch):
    engine = card_engine(tmp_path, RTX_3090, L4, environ={"CUDA_VISIBLE_DEVICES": "1"})
    started = {}

    def start(argv, *, env, **_):
        started["env"] = env
        raise OSError("not started in this test")

    monkeypatch.setattr(pytorch_engine.host_platform, "start", start)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")  # the owner's, as the agent's environment holds it
    server = tmp_path / "server.py"
    server.write_text("# a server file of the owner's\n")
    with pytest.raises(Exception, match="not started in this test"):
        engine._start("/usr/bin/python3", str(server), [TAG], None)
    assert started["env"]["CUDA_VISIBLE_DEVICES"] == "1" and started["env"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_the_server_environment_names_a_card_only_by_its_number(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    assert pytorch_engine.server_environment(tmp_path, 2)["CUDA_VISIBLE_DEVICES"] == "2"
    unpinned = pytorch_engine.server_environment(tmp_path)
    assert "CUDA_VISIBLE_DEVICES" not in unpinned and "CUDA_DEVICE_ORDER" not in unpinned, "a Mac's: unchanged"
    with pytest.raises((TypeError, ValueError)):
        pytorch_engine.server_environment(tmp_path, "0,1")


def test_a_mac_never_asks_nvidia_smi(tmp_path):
    asked = []
    engine = PytorchFacts(agent.settings_for(tmp_path), probes=Probes(
        system=lambda: "Darwin", run=lambda argv: asked.append(list(argv)) or ("51539607552" if argv[:2] == ["sysctl", "-n"]
                                                                            else None)))
    assert engine._budget() == (int(51539607552 * 0.75), "three quarters of memory")
    assert engine._reserve() == pytorch_engine.default_reserve(51539607552)
    assert not [argv for argv in asked if argv[0] == "nvidia-smi"]


def test_cards_are_read_once_they_answer_and_asked_again_a_minute_after_they_did_not(tmp_path, monkeypatch):
    asked = []
    engine = PytorchFacts(agent.settings_for(tmp_path), probes=a_linux_machine(None, asked=asked), environ={})
    assert engine._cards() == [] and engine._cards() == []
    assert sum(argv == NVIDIA_CARDS for argv in asked) == 1, "not asked again at once"
    engine._nvidia_asked -= pytorch_engine.NO_CARDS_KEPT_S
    engine.probes = a_linux_machine(T4, asked=asked)
    assert [card["name"] for card in engine._cards()] == ["Tesla T4"]
    engine._cards()
    assert sum(argv == NVIDIA_CARDS for argv in asked) == 2, "read once it answered"


# --- the card's memory ---


async def test_before_the_server_runs_the_budget_is_the_cards_memory_and_the_reserve_1_gb(tmp_path):
    engine = card_engine(tmp_path, RTX_3090, L4, environ={"CUDA_VISIBLE_DEVICES": "1"})
    async with agent.client(engine) as c:
        facts = await engine.describe(c)
    assert facts["memory"] == {"budget_bytes": 23034 * MIB, "budget_from": "card", "reserve_bytes": 1 * GB,
                               "total_bytes": 23034 * MIB}, "card 1, the L4, the one the owner left"
    assert card_engine(tmp_path, RTX_3090, reserve_memory_gb=3)._reserve() == 3 * GB, "the owner's word first"


async def test_the_cards_memory_as_the_server_says_it_is_the_budget_once_it_has(tmp_path):
    engine = card_engine(tmp_path, RTX_3090)
    engine._current = lambda: {"pid": 1, "tags": []}
    engine._alive = lambda record, fresh=False: True

    def answer(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "plan": None, "data": [], "busy": 0, "memory": {
                "budget_bytes": 25_300_000_000, "budget_from": "card", "reserve_bytes": GB,
                "available_bytes": 24 * GB, "held_bytes": 0, "counted_bytes": 0, "total_bytes": 25_300_000_000}})
        return httpx.Response(200)

    async with httpx.AsyncClient(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(answer)) as c:
        facts = await engine.describe(c)
    assert facts["memory"]["budget_from"] == "card" and engine._budget() == (25_300_000_000, "card")


async def test_a_build_that_could_never_fit_the_card_is_refused_before_its_weights_move(tmp_path):
    hub = agent.Hub()
    engine = card_engine(tmp_path, T4, spec={**SPEC, "memory_bytes": 16 * GB}, hub=hub)
    with pytest.raises(Exception, match=r"does_not_fit: needs 16\.0 GB, more than this machine can ever give it: its "
                                        r"budget less its reserve is 15\.1 GB \(the card's memory, 16\.1 GB, less the "
                                        r"1\.0 GB reserve\)"):
        await agent.pull(engine)
    assert not {p for p in hub.fetched() if p.endswith(".safetensors")}


# --- bfloat16 below compute capability 8.0 ---


async def test_a_bfloat16_build_is_refused_on_a_card_below_8_0_before_anything_is_fetched(tmp_path):
    hub = agent.Hub()
    engine = card_engine(tmp_path, T4, spec=BFLOAT16, hub=hub)
    with pytest.raises(Exception) as refused:
        await agent.pull(engine)
    assert str(refused.value).endswith(
        "bfloat16 is not run on this machine's card (compute capability 7.5): a card below 8.0 has no bfloat16 of its "
        "own — catalogue the build in float16 or float32 for it; none of its weights were downloaded")
    assert hub.seen == [], "nothing asked of the hub"
    assert not (tmp_path / "models" / directory_name(engine.specs[TAG])).exists()
    await agent.pull(card_engine(tmp_path, T4))  # the same build in float16 is fetched


async def test_a_bfloat16_build_is_fetched_for_a_card_of_8_0_or_higher(tmp_path):
    engine = card_engine(tmp_path, RTX_3090, spec=BFLOAT16)
    await agent.pull(engine)
    assert modelhub.is_complete(tmp_path / "models" / directory_name(engine.specs[TAG]))


async def test_a_bfloat16_build_already_on_disk_is_refused_on_a_card_below_8_0_and_not_reported(tmp_path):
    engine = card_engine(tmp_path, RTX_3090, spec=BFLOAT16)
    await agent.pull(engine)
    assert [row["tag"] for row in engine._on_disk()] == [TAG]
    engine._nvidia, engine._nvidia_asked = None, -pytorch_engine.NO_CARDS_KEPT_S  # read again: a T4 now
    engine.probes = a_linux_machine(T4)
    assert engine._on_disk() == [], "not reported on disk: an on_demand host is never routable for it"
    assert TAG not in engine._plan()["builds"]
    async with agent.client(engine) as c:
        facts = await engine.describe(c)
    assert facts["models_failed"][TAG].startswith("bfloat16 is not run on this machine's card (compute capability 7.5)")
    async with agent.client(engine) as c:
        with pytest.raises(Exception, match="bfloat16 is not run on this machine's card"):
            await engine.hold(c, TAG, pinned=True)


async def test_where_the_cards_capability_is_unread_the_server_checks_it(tmp_path):
    engine = card_engine(tmp_path, ("NVIDIA L4", 23034, "unknown"), spec=BFLOAT16)
    assert engine._card_refusal(engine.specs[TAG]) is None
    await agent.pull(engine)
