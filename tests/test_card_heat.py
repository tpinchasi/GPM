"""A card that has slowed itself down is noticed, said once, and its machine is not rented again for
a while (D396). Found live: a rented card at 84 °C ran at 787 of its 2,430 MHz for most of a session,
and nothing in the pool said so.

What the agent reads, against what `nvidia-smi` would print and a tree of the kernel's files; what
the pool makes of it, as pure functions and through the supervisor's own pass, against the fake
provider. No card, no tool, nothing rented."""

import json
import sys
import time

import httpx
import pytest
from fakes.harness import APP_KEY, EngineSpec, ServerHandle, pool_harness
from gpm_agent import facts as agent_facts
from gpm_server import card_heat
from gpm_server.config import SlowedCardsConfig
from gpm_server.db import Database
from gpm_server.ledger import EventLog
from gpm_server.providers import FakeProvider, default_offer
from gpm_server.strategies import Load
from gpm_server.supervisor import Supervisor, hostagent
from gpm_server.supervisor.card_watch import CardWatch
from gpm_server.supervisor.control import create_control_app
from pydantic import ValidationError
from test_agent import AGENT_KEY, agent_block
from test_agent_amd_cards import RX_7900_XTX, KernelFiles
from test_workload_fleet import make_fleet, offers

CFG = SlowedCardsConfig()
ADMIN_KEY = "gpmx_multi_admin"
EVENT, THROTTLE, NEITHER = (" ".join(form) for form in agent_facts.NVIDIA_DETAILS_NOW)
CARDS = " ".join(agent_facts.NVIDIA_CARDS)
DETAILS = " ".join(agent_facts.NVIDIA_DETAILS)

# --- what the agent reads ---


class Tool:
    """An `nvidia-smi` that answers the queries it is given and refuses every other."""

    def __init__(self, answers, takes_s=0.0):
        self.answers, self.asked, self.now, self.takes_s = answers, [], 1000.0, takes_s
        self.probes = agent_facts.Probes(system=lambda: "Linux", machine=lambda: "x86_64", run=self.run,
                                         read=lambda path: None, sysfs="/nowhere", clock=lambda: self.now)

    def run(self, command):
        self.asked.append(" ".join(command))
        said = self.answers.get(self.asked[-1])
        self.now += self.takes_s if said is None else 0.0
        return said

    def look(self):
        self.asked.clear()
        return agent_facts.accelerators(self.probes)


ONE = "NVIDIA RTX PRO 6000, 97887\n"


def test_a_cards_heat_and_clock_are_read_in_the_run_that_reads_its_details():
    tool = Tool({CARDS: ONE, EVENT: "12.0, 580.95.05, 84, 787, 2430, 99, 0x0000000000000020\n"})
    (card,) = tool.look()
    assert card["compute_capability"] == "12.0" and card["driver"] == "580.95.05"
    assert (card["temperature_c"], card["core_clock_mhz"], card["core_clock_max_mhz"], card["busy_percent"]) == (
        84, 787, 2430, 99)
    assert card["clock_held_by"] == ["software_thermal_slowdown"]
    assert tool.asked == [CARDS, EVENT], "no run of the tool beyond the two there were"


@pytest.mark.parametrize("form, held", [(THROTTLE, ["power_cap"]), (NEITHER, None)])
def test_an_older_tool_is_asked_by_the_name_it_knows_and_asked_no_other_again(form, held):
    line = "8.6, 470.82.01, 60, 1400, 2100, 90" + (", 0x4" if held else "")
    tool = Tool({CARDS: ONE, form: line + "\n"})
    (card,) = tool.look()
    assert card["core_clock_mhz"] == 1400 and card.get("clock_held_by") == held
    assert tool.asked[-1] == form
    tool.look()
    assert tool.asked == [CARDS, form]
    tool.now += agent_facts.NVIDIA_FORM_KEPT_S
    tool.answers[EVENT] = line + "\n"  # its driver was upgraded meanwhile
    tool.look()
    assert tool.asked == [CARDS, EVENT]


def test_a_tool_that_knows_none_of_it_says_what_it_said_before():
    tool = Tool({CARDS: ONE, DETAILS: "8.6, 470.82.01\n"})
    for _ in range(2):
        (card,) = tool.look()
        assert card == {"kind": "cuda", "name": "NVIDIA RTX PRO 6000", "memory_bytes": 97887 * 1024 * 1024,
                        "unified": False, "compute_capability": "8.6", "driver": "470.82.01"}
    assert tool.asked == [CARDS, DETAILS]


def test_a_run_that_took_all_its_time_is_not_followed_by_the_other_forms():
    tool = Tool({CARDS: ONE, DETAILS: "8.6, 580.1\n"}, takes_s=5.0)
    assert tool.look()[0]["compute_capability"] == "8.6"
    assert tool.asked == [CARDS, EVENT, DETAILS]


def test_a_form_that_worked_and_fails_once_costs_that_look_its_figures_alone():
    tool = Tool({CARDS: ONE, EVENT: "12.0, 580.1, 50, 2000, 2430, 90, 0x0\n", DETAILS: "12.0, 580.1\n"})
    assert tool.look()[0]["clock_held_by"] == []
    said = tool.answers.pop(EVENT)
    (card,) = tool.look()
    assert card["compute_capability"] == "12.0" and "core_clock_mhz" not in card
    tool.answers[EVENT] = said
    assert tool.look()[0]["core_clock_mhz"] == 2000


def test_a_figure_a_card_does_not_give_is_absent_never_zero():
    tool = Tool({CARDS: ONE, EVENT: "8.6, 580.1, [N/A], [Not Supported], 0, [Unknown Error], [N/A]\n"})
    (card,) = tool.look()
    assert not {"temperature_c", "core_clock_mhz", "core_clock_max_mhz", "busy_percent", "clock_held_by"} & set(card)
    assert card["driver"] == "580.1"
    tool.answers[EVENT] = "one line that reads as nothing\n"
    assert tool.look()[0]["name"] == "NVIDIA RTX PRO 6000"


def test_an_idle_card_is_zero_percent_busy_and_an_unknown_bit_is_said_as_other():
    tool = Tool({CARDS: ONE, EVENT: "8.6, 580.1, 31, 210, 2430, 0, 0x0000000000001001\n"})
    (card,) = tool.look()
    assert card["busy_percent"] == 0 and card["clock_held_by"] == ["idle", "other"]


def test_apples_card_says_nothing_of_the_kind():
    probes = agent_facts.Probes(system=lambda: "Darwin", machine=lambda: "arm64", run=lambda command: None)
    (card,) = agent_facts.accelerators(probes)
    assert set(card) == {"kind", "name", "memory_bytes", "unified"}


@pytest.mark.skipif(sys.platform == "win32", reason="the kernel's file names cannot be made on Windows")
def test_an_amd_cards_heat_and_clock_are_read_from_its_drivers_files(tmp_path):
    kernel = KernelFiles(tmp_path / "machine")
    kernel.module()
    home = kernel.device("0000:03:00.0", **RX_7900_XTX)
    probes = agent_facts.Probes(system=lambda: "Linux", machine=lambda: "x86_64", run=lambda command: None,
                                read=lambda path: None, sysfs=str(kernel.root), dev=str(kernel.dev))
    figures = {"temperature_c", "core_clock_mhz", "core_clock_max_mhz", "busy_percent"}
    assert not figures & set(agent_facts.accelerators(probes)[0])

    (home / "gpu_busy_percent").write_text("98\n")
    (home / "pp_dpm_sclk").write_text("0: 500Mhz \n1: 900Mhz *\n2: 2482Mhz \n")
    (card,) = agent_facts.accelerators(probes)
    assert (card["core_clock_mhz"], card["core_clock_max_mhz"], card["busy_percent"]) == (900, 2482, 98)

    sensors = home / "hwmon" / "hwmon3"
    sensors.mkdir(parents=True)
    for name, said in (("temp1_label", "edge"), ("temp1_input", "88000"), ("temp2_label", "junction"),
                       ("temp2_input", "101000"), ("freq1_label", "sclk"), ("freq1_input", "870000000")):
        (sensors / name).write_text(said + "\n")
    (card,) = agent_facts.accelerators(probes)
    assert card["temperature_c"] == 88 and card["core_clock_mhz"] == 870
    assert "clock_held_by" not in card, "the files do not say what holds it"
    (sensors / "temp1_label").unlink()
    (card,) = agent_facts.accelerators(probes)
    assert card["junction_temperature_c"] == 101 and "temperature_c" not in card, "said as what it is"
    assert not figures & set(agent_facts.amd_cards(probes)[0]), "the engines' own looks read none of it"


# --- what the pool makes of it ---

HOT = {"kind": "cuda", "name": "NVIDIA RTX PRO 6000", "temperature_c": 84, "core_clock_mhz": 787,
       "core_clock_max_mhz": 2430, "busy_percent": 99, "clock_held_by": ["software_thermal_slowdown"]}
WELL = {**HOT, "temperature_c": 70, "core_clock_mhz": 2300, "clock_held_by": []}
IDLE = {**HOT, "temperature_c": 40, "core_clock_mhz": 210, "busy_percent": 0, "clock_held_by": ["idle"]}


def facts(*cards, **more):
    return {"accelerators": list(cards), **more}


def judged(**changes):
    said = {key: value for key, value in {**HOT, **changes}.items() if value is not None}
    (card,) = card_heat.cards_of(facts(said))
    return card_heat.judge(card, CFG)


@pytest.mark.parametrize("changes, state", [
    ({}, "slowed"),
    ({"clock_held_by": ["hardware_slowdown"]}, "slowed"),
    ({"clock_held_by": ["power_cap", "hardware_thermal_slowdown"]}, "slowed"),
    ({"clock_held_by": ["power_cap"]}, "not_slowed"),
    ({"clock_held_by": ["application_clocks"], "temperature_c": 95}, "not_slowed"),
    ({"clock_held_by": []}, "not_slowed"),
    ({"core_clock_mhz": 1215}, "not_slowed"),            # half is not below half
    ({"busy_percent": 10}, "not_judged"),
    ({"busy_percent": None}, "not_judged"),
    ({"core_clock_max_mhz": None}, "not_judged"),
    ({"clock_held_by": None}, "not_slowed"),             # 84 °C alone is not taken for heat
    ({"clock_held_by": None, "temperature_c": 85}, "slowed"),
    ({"clock_held_by": None, "temperature_c": None}, "not_judged"),
    ({"clock_held_by": None, "temperature_c": None, "junction_temperature_c": 101}, "not_judged"),
])
def test_a_card_is_slowed_only_when_busy_far_below_its_clock_and_held_there_by_heat_or_hardware(changes, state):
    found = judged(**changes)
    assert found.state == state and found.reasons


def test_a_judgement_made_without_the_makers_reason_says_so():
    assert "is not said; taken for heat" in judged(clock_held_by=None, temperature_c=90).reasons[-1]


@pytest.mark.parametrize("said", [
    None, [], "text", {}, {"accelerators": None}, {"accelerators": "x"}, {"accelerators": [None, 3, "x", {}]},
    facts({"name": ["x"], "temperature_c": "84", "busy_percent": True, "core_clock_mhz": float("nan")}),
    facts({"temperature_c": 10 ** 400, "core_clock_mhz": -5, "busy_percent": 101}),
])
def test_what_is_not_a_cards_figures_is_no_card(said):
    assert card_heat.cards_of(said) == []


def test_an_untrusted_answer_is_bounded():
    many = card_heat.cards_of(facts(*[{**HOT, "name": "n\x00\n" * 5000, "clock_held_by": [{}, "evil", "power_cap"] * 999}] * 500))
    assert len(many) == card_heat.MOST_CARDS
    assert len(many[0].name) < 130 and many[0].name.isprintable() and many[0].held_by == ("power_cap",)
    assert card_heat.look_age_s({"cards_read_age_s": float("inf")}) == 0.0


def follow(*steps, every=10.0, track=None, at=0.0):
    """A track over looks `every` seconds apart: each step is a card and how many looks find it so."""
    track = track or card_heat.Track()
    for said, looks in steps:
        (card,) = card_heat.cards_of(facts(said))
        for _ in range(looks):
            track, at = card_heat.follow(track, card, at, CFG), at + every
    return track


def test_it_takes_five_minutes_over_many_looks():
    assert not follow((HOT, 30)).slowed, "290 s"
    assert follow((HOT, 31)).slowed
    assert not follow((HOT, 2), every=3600.0).slowed, "two looks an hour apart are not an hour"


FULL = {**WELL, "core_clock_mhz": 2430}
CAPPED = {**HOT, "clock_held_by": ["power_cap"]}


def noticed_after(looks, hours=8):
    """After how many seconds a card found so, look after look every 10 s, counts as slowed; None: never."""
    track = card_heat.Track()
    for number in range(int(hours * 360)):
        (card,) = card_heat.cards_of(facts(looks(number)))
        track = card_heat.follow(track, card, number * 10.0, CFG)
        if track.slowed:
            return number * 10
    return None


def jobs(*parts):
    """The same job again and again: each part a card and for how many seconds."""
    one = [said for said, seconds in parts for _ in range(seconds // 10)]
    return lambda number: one[number % len(one)]


def noisy(share, seed, usual=HOT, other=FULL):
    import random

    chance = random.Random(seed)
    return lambda number: other if chance.random() < share else usual


@pytest.mark.parametrize("looks, within", [
    (jobs((HOT, 10)), 300),
    (jobs((FULL, 20), (HOT, 160), (IDLE, 20)), 500),
    (jobs((FULL, 10), (HOT, 240), (IDLE, 10)), 340),
    (jobs((HOT, 10), (IDLE, 10)), 600),
    (jobs((HOT, 50), (CAPPED, 10)), 460),  # at one look in six its power cap alone is said to hold it
])
def test_a_card_slowed_for_most_of_its_work_is_noticed_however_its_looks_are_mixed(looks, within):
    assert noticed_after(looks) <= within


def test_a_fifth_of_the_looks_finding_it_well_does_not_hide_it():
    after = [noticed_after(noisy(0.2, seed)) for seed in range(200)]
    assert None not in after and max(after) <= 1200


@pytest.mark.parametrize("looks", [
    jobs((HOT, 20), (FULL, 100)),
    jobs((FULL, 60), (HOT, 40), (IDLE, 20)),
    noisy(0.2, 1, usual=FULL, other=HOT),
])
def test_a_healthy_card_hot_for_moments_never_counts(looks):
    assert noticed_after(looks, hours=48) is None


def test_work_that_ended_long_before_is_another():
    assert not follow((HOT, 25), (IDLE, 40), (HOT, 25)).slowed
    assert follow((HOT, 25), (IDLE, 30), (HOT, 25)).slowed


def test_the_same_look_answered_again_is_not_another():
    (card,) = card_heat.cards_of(facts(HOT))
    track = card_heat.follow(card_heat.Track(), card, 100.0, CFG)
    assert card_heat.follow(track, card, 100.1, CFG) is track


def test_it_is_over_only_once_it_has_run_without_it_as_long():
    slowed = follow((HOT, 31))
    assert follow((WELL, 29), track=slowed, at=310.0).slowed
    assert not follow((WELL, 30), track=slowed, at=310.0).slowed
    assert follow((WELL, 20), (HOT, 10), (WELL, 15), track=slowed, at=310.0).slowed


def test_a_rest_does_not_end_it_however_long_and_healthy_work_adds_up_across_rests():
    slowed = follow((HOT, 31), (WELL, 20), (IDLE, 60))
    assert slowed.slowed and slowed.level_s == 100.0, "two hundred seconds of healthy work stand"
    assert follow((WELL, 9), track=slowed, at=1110.0).slowed
    assert not follow((WELL, 10), track=slowed, at=1110.0).slowed
    assert follow((HOT, 31), (IDLE, 6 * 360)).slowed, "six idle hours end nothing"


def test_a_healthy_card_working_in_short_pieces_ends_it():
    pieces = [(WELL, 12), (IDLE, 48)]  # two minutes of work, eight of nothing
    assert follow((HOT, 31), *pieces * 2).slowed
    assert not follow((HOT, 31), *pieces * 3).slowed


def test_a_slowed_card_working_in_short_pieces_far_apart_is_not_noticed():
    """The spec says so: what is counted towards noticing is forgotten over a longer gap."""
    assert not follow(*[(HOT, 24), (IDLE, 48)] * 20).slowed
    assert follow(*[(HOT, 24), (IDLE, 24)] * 2).slowed


@pytest.mark.parametrize("wrong", [{"clock_below": 0}, {"clock_below": 1.5}, {"for_minutes": 0}, {"hot_c": 10}, {"hot": 1}])
def test_a_threshold_that_means_nothing_is_refused(wrong):
    with pytest.raises(ValidationError):
        SlowedCardsConfig.model_validate(wrong)


# --- the watch: one event an episode ---


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "gpm.sqlite3")
    yield database
    database.close()


class Watched:
    def __init__(self, db, settings=CFG):
        self.now, self.events, self.settings = 0.0, EventLog(db), settings
        self.watch = CardWatch(self.events, lambda: self.settings, clock=lambda: self.now)

    def looks(self, count, *cards, host="box", shares=None, **more):
        begun = []
        for _ in range(count):
            self.now += 10.0
            episode = self.watch.look(host, facts(*cards, **more), shares)
            if episode is not None:
                begun.append(episode)
                self.events.record("card_slowed", episode.why, numbers=episode.numbers, host_id=host)
        return begun

    def over(self):
        return self.events.recent(50, kind="card_slowed_over")


def test_an_episode_is_said_once_with_its_figures_and_its_end_once(db):
    watched = Watched(db)
    (episode,) = watched.looks(200, WELL, HOT)
    assert "787 of 2430 MHz (32%)" in episode.why and "84 °C" in episode.why and "card 1" in episode.why
    assert episode.numbers["core_clock_mhz"] == 787 and episode.numbers["cards_slowed"] == 1
    assert not watched.looks(5, WELL, WELL) and not watched.looks(100, HOT, HOT), "still the same episode"
    assert not watched.over()
    watched.looks(100, WELL, WELL)
    assert len(watched.over()) == 1
    assert watched.watch.view("box")["slowed"] is False
    assert len(watched.looks(40, WELL, HOT)) == 1, "and another is another"


def test_a_restarted_supervisor_does_not_say_the_same_episode_again(db):
    assert len(Watched(db).looks(40, HOT)) == 1
    again = Watched(db)
    assert again.looks(1, WELL) == [] and again.looks(29, WELL) == []
    assert again.watch.slowed("box") and not again.over(), "not ended before it was seen to run without it as long"
    assert again.looks(40, HOT) == [] and again.watch.slowed("box")
    again.looks(40, WELL)
    assert len(again.over()) == 1 and again.watch.slowed("box") is None


def test_hosts_on_one_machine_say_it_once_and_two_machines_each_say_it(db):
    watched = Watched(db)
    said = [e.host_id for _ in range(60) for host, shares in (("a", "m1"), ("b", "m1"), ("c", "m2"))
            for e in watched.looks(1, HOT, host=host, shares=shares)]
    assert sorted(said) in (["a", "c"], ["b", "c"])


def test_a_look_answered_again_while_the_tool_hangs_adds_nothing(db):
    watched = Watched(db)
    for age in range(0, 1000, 10):
        assert watched.looks(1, HOT, cards_read_age_s=age) == []


def test_turned_off_it_watches_nothing_and_an_agent_that_says_none_changes_nothing(db):
    watched = Watched(db, SlowedCardsConfig(enabled=False))
    assert watched.looks(100, HOT) == [] and watched.watch.view("box") is None
    older = Watched(db)
    assert older.looks(100, {"kind": "cuda", "name": "x", "memory_bytes": 1}) == []
    assert older.watch.view("box") is None and older.watch.machines == {}


def test_a_card_gone_from_the_answers_does_not_keep_an_episode_open(db):
    watched = Watched(db)
    assert len(watched.looks(40, WELL, HOT)) == 1
    watched.looks(400, WELL)
    assert len(watched.over()) == 1


# --- through the supervisor ---


def agent_saying(said):
    """An agent whose facts are `said`, over the pool's own protocol; its model set is taken."""
    def answer(request):
        if request.url.path.endswith("/facts"):
            return httpx.Response(200, json={"agent": {"version": "0", "protocol": "1"}, "engine": {}, **said})
        return httpx.Response(200, json={"models": []})
    return httpx.MockTransport(answer)


def test_an_owned_machines_slowed_card_is_an_event_and_is_shown_and_it_serves_on(monkeypatch):
    with pool_harness([EngineSpec(id="box", resident={"m"})], model_set=["m"],
                      host_overrides={"box": agent_block(monkeypatch)},
                      extra_config={"auth": {"app_keys": [APP_KEY], "admin_keys": [ADMIN_KEY]}}) as pool:
        supervisor, now = pool.supervisor, [0.0]
        supervisor.cards.clock = lambda: now[0]
        supervisor._agent_transport = agent_saying(facts(HOT))
        for _ in range(35):
            now[0] += 10.0
            pool.loop.run(supervisor.pass_once())
        (event,) = supervisor.events.recent(20, kind="card_slowed")
        assert event["host_id"] == "box" and event["numbers"]["temperature_c"] == 84
        assert "avoid_until" not in event["numbers"] and not supervisor.events.recent(5, kind="machine_avoided")
        assert supervisor.hosts["box"].state.value == "ready"
        server = ServerHandle(create_control_app(supervisor, pool.config), pool.loop)
        try:
            with httpx.Client(base_url=server.base_url, headers={"Authorization": f"Bearer {ADMIN_KEY}"}) as http:
                detail = http.get("/pool/hosts/box").json()["cards"]
                (host,) = http.get("/pool/status").json()["hosts"]
        finally:
            server.stop()
        assert detail["slowed"] and detail["cards"][0]["core_clock_mhz"] == 787 and detail["cards"][0]["reasons"]
        assert host["agent"]["cards"]["slowed"] is True


async def rented(db, tmp_path, monkeypatch, provider=None, looks=35, **teardown):
    """A rented host whose agent says its card is hot, over `looks` of the supervisor's looks."""
    provider = provider or FakeProvider(offers=offers())
    fleet = make_fleet(db, provider, teardown={"idle_minutes": 1, **teardown})
    supervisor = Supervisor(fleet.config, db, provider=provider)
    supervisor.fleet = fleet
    host = await fleet.prepare(max_spend=1.00, max_hours=2)
    host.agent = hostagent.RentedAgent(url="http://agent", secret=AGENT_KEY)
    host.dial_url = "http://127.0.0.1:1"
    fleet._agent_transport = agent_saying(facts(HOT))
    now = [0.0]
    supervisor.cards.clock = lambda: now[0]
    for _ in range(looks):
        now[0] += 10.0
        await supervisor._probe_rented()
    return supervisor, fleet, host


async def test_a_rented_machine_is_put_aside_for_days_and_its_host_works_on(db, tmp_path, monkeypatch):
    supervisor, fleet, host = await rented(db, tmp_path, monkeypatch)
    machine = host.offer.machine_id
    (event,) = supervisor.events.recent(20, kind="card_slowed")
    assert event["numbers"]["machine"] == machine and "not rented again for 7 days" in event["summary"]
    assert event["numbers"]["avoid_until"] == pytest.approx(time.time() + 7 * 86400, abs=60)
    assert not host.released and host.state != "draining"
    assert "slowed itself down" in fleet.avoided_now()[machine]
    assert machine in fleet._policy_with_avoided(fleet.rented.offer_policy).avoid_machines

    again = make_fleet(db, FakeProvider(offers=offers()))  # a supervisor started later
    assert "slowed itself down" in again.avoided_now()[machine]


async def test_the_days_count_from_its_release(db, tmp_path, monkeypatch):
    supervisor, fleet, host = await rented(db, tmp_path, monkeypatch)
    machine = host.offer.machine_id
    fleet.slowed_machines[machine] = (time.time() + 3600, "nearly over")  # rented for almost all of the seven days
    await fleet.destroy(host, "its lease ended")
    assert fleet.slowed_machines[machine][0] == pytest.approx(time.time() + 7 * 86400, abs=60)


async def test_a_class_of_machine_is_never_put_aside_whole(db, tmp_path, monkeypatch):
    import dataclasses

    provider = FakeProvider(offers=offers())
    provider.capabilities = dataclasses.replace(provider.capabilities, machine_ids_are_machines=False)
    supervisor, fleet, host = await rented(db, tmp_path, monkeypatch, provider=provider)
    (event,) = supervisor.events.recent(20, kind="card_slowed")
    assert "names a class of machine" in event["summary"] and event["numbers"]["avoid_until"] is None
    await fleet.destroy(host, "done")
    assert fleet.avoided_now() == {}


async def test_putting_machines_aside_can_be_turned_off_alone(db, tmp_path, monkeypatch):
    supervisor, fleet, host = await rented(db, tmp_path, monkeypatch, avoid_slowed_machine_days=0)
    assert len(supervisor.events.recent(20, kind="card_slowed")) == 1
    assert host.offer.machine_id not in fleet.slowed_machines


async def test_an_operator_has_the_machines_back_by_setting_the_days_to_0(db, tmp_path, monkeypatch):
    supervisor, fleet, host = await rented(db, tmp_path, monkeypatch)
    machine = host.offer.machine_id
    await fleet.destroy(host, "done")
    fleet.avoid("m-other", "never started")
    assert set(fleet.avoided_now()) == {machine, "m-other"}
    fleet.rented.teardown.avoid_slowed_machine_days = 0
    assert set(fleet.avoided_now()) == {"m-other"}, "and no other avoidance is lifted"

    again = make_fleet(db, FakeProvider(offers=offers()), teardown={"avoid_slowed_machine_days": 0})
    assert set(again.avoided_now()) == {"m-other"}
    again.rented.teardown.avoid_slowed_machine_days = 7
    assert set(again.avoided_now()) == {machine, "m-other"}


async def test_a_host_whose_card_slowed_itself_down_is_released_where_it_would_be_parked(db, tmp_path, monkeypatch):
    supervisor, fleet, host = await rented(db, tmp_path, monkeypatch)
    await fleet.park(host, "no traffic")
    assert host.released and host.host_id not in fleet.hosts
    (event,) = supervisor.events.recent(5, kind="released")
    assert "released rather than parked" in event["summary"] and "slowed itself down" in event["summary"]


async def parked(db):
    fleet = make_fleet(db, FakeProvider(offers=offers()), teardown={"idle_minutes": 1})
    host = await fleet.prepare(max_spend=1.00, max_hours=2)
    await fleet.park(host, "between runs")
    assert host.state == "parked"
    return fleet, host, fleet.open_lease(workers=4, max_hours=2, max_spend=1.0, allow_rent=True)


async def test_a_parked_host_on_such_a_machine_is_not_started_again_and_the_pass_releases_it(db):
    fleet, host, lease = await parked(db)
    prepared_under = host.lease_id
    fleet.avoid_slowed_machine(host, "787 of 2430 MHz")
    assert await fleet.restart_parked(lease) is None
    assert host.state == "parked" and fleet.leases.get(prepared_under).is_open, "only passed over"
    await fleet.release_parked_put_aside()
    assert host.released and not billing(fleet)
    assert not fleet.leases.get(prepared_under).is_open and fleet.leases.get(lease.lease_id).is_open


def billing(fleet):
    return [i for i in fleet.provider.instances.values() if i.state != "destroyed"]


DEMAND = {"ready_workers_higher_tiers": 0, "idle_seconds": {}, "pressure": True,
          "load": Load(busy_workers=0, ready_workers=0, waiting=8)}


def fleet_that_rents_at_once(db, allocation):
    return make_fleet(db, FakeProvider(offers=offers()), allocation=allocation,
                      dynamic={"window_s": 0, "ramp_backoff_s": 0}, teardown={"idle_minutes": 1})


@pytest.mark.parametrize("allocation", ["lease", "dynamic"])
async def test_nothing_is_rented_under_the_lease_a_released_parked_host_closed(db, allocation):
    fleet = fleet_that_rents_at_once(db, allocation)
    fleet.rented.teardown.avoid_slowed_machine_days = 0
    host = await fleet.prepare(max_spend=1.00, max_hours=2)
    host.card_slowed = "787 of 2430 MHz"
    await fleet.park(host, "between runs")
    assert host.state == "parked"
    host.idle_since, fleet.unit().idle_gate = time.time(), True  # load would start it again at once
    fleet.rented.teardown.avoid_slowed_machine_days = 7
    await fleet.pass_once(**DEMAND)
    assert host.released and not fleet.leases.get(host.lease_id).is_open
    assert not billing(fleet) and not fleet.hosts


@pytest.mark.parametrize("allocation", ["lease", "dynamic"])
async def test_nothing_is_rented_under_a_lease_closed_since_the_caller_read_it(db, allocation, monkeypatch):
    fleet = fleet_that_rents_at_once(db, allocation)
    lease = fleet.open_lease(workers=4, max_hours=2, max_spend=1.0, allow_rent=True)
    search = fleet.provider.search_offers

    async def closed_meanwhile(query):
        if fleet.leases.get(lease.lease_id).is_open:
            fleet.leases.close(lease.lease_id, "the operator closed it")
        return await search(query)

    monkeypatch.setattr(fleet.provider, "search_offers", closed_meanwhile)
    await fleet.acquire([lease], 0, pressure=True, load=DEMAND["load"])
    assert not fleet.provider.instances and not fleet.hosts
    assert "no longer an open lease" in fleet.events.recent(5, kind="rent_refused")[0]["summary"]


@pytest.mark.parametrize("allocation", ["lease", "dynamic"])
async def test_an_outbid_host_on_such_a_machine_is_released_and_another_machine_rented(db, allocation):
    fleet = fleet_that_rents_at_once(db, allocation)
    fleet.open_lease(workers=4, max_hours=2, max_spend=1.0, allow_rent=True)
    await fleet.pass_once(**DEMAND)
    (host,) = fleet.hosts.values()
    fleet.avoid_slowed_machine(host, "787 of 2430 MHz")
    fleet.provider.evict(host.instance.instance_id)
    await fleet.pass_once(**DEMAND)
    assert host.released
    (event,) = fleet.events.recent(20, kind="eviction")
    assert event["numbers"]["action"] == "replace" and "not won back" in event["numbers"]["reasons"][0]
    assert "slowed itself down" in event["summary"]
    (other,) = fleet.hosts.values()
    assert other.offer.machine_id != host.offer.machine_id


@pytest.mark.parametrize("allocation", ["lease", "dynamic"])
async def test_an_outbid_prepared_host_on_such_a_machine_is_not_replaced(db, allocation):
    fleet = fleet_that_rents_at_once(db, allocation)
    host = await fleet.prepare(max_spend=1.00, max_hours=2)
    fleet.avoid_slowed_machine(host, "787 of 2430 MHz")
    fleet.provider.evict(host.instance.instance_id)
    await fleet.pass_once(**DEMAND)
    assert host.released and not fleet.leases.get(host.lease_id).is_open and not billing(fleet)
    assert not fleet.events.recent(20, kind="rent_refused"), "its closed lease was not even weighed"


async def test_an_outbid_host_is_won_back_where_the_operator_lifted_it(db):
    fleet = make_fleet(db, FakeProvider(offers=offers()), teardown={"avoid_slowed_machine_days": 0})
    host = await fleet.prepare(max_spend=1.00, max_hours=2)
    host.card_slowed = "787 of 2430 MHz"
    fleet.provider.evict(host.instance.instance_id)
    await fleet.handle_evictions()
    assert not host.released and host.rebid_at is not None


async def test_a_parked_host_avoided_for_another_reason_is_started_as_before(db):
    fleet, host, lease = await parked(db)
    fleet.avoid(host.offer.machine_id, "a bid on it lost")
    assert await fleet.restart_parked(lease) is host


async def test_a_parked_host_is_started_again_once_the_operator_lifted_it(db):
    fleet, host, lease = await parked(db)
    fleet.avoid_slowed_machine(host, "787 of 2430 MHz")
    host.card_slowed = "787 of 2430 MHz"
    fleet.rented.teardown.avoid_slowed_machine_days = 0
    assert await fleet.restart_parked(lease) is host


async def test_what_a_rented_machine_says_never_stops_the_look_at_it(db, tmp_path, monkeypatch):
    supervisor, fleet, host = await rented(db, tmp_path, monkeypatch, looks=0)
    for said in (json.loads('{"accelerators": [{"busy_percent": NaN}], "machine_id": {}, "cards_read_age_s": []}'),
                 facts({**HOT, "clock_held_by": {"a": 1}, "name": 7})):
        supervisor._look_at_cards(host.host_id, said, host)
    assert not supervisor.events.recent(20, kind="card_slowed")


# --- the avoid list, now holding machines for days ---


async def test_a_shorter_reason_does_not_bring_a_machine_back_sooner_nor_a_restart(db):
    fleet = make_fleet(db, FakeProvider(offers=[default_offer("o", "m")]))
    until = fleet.avoid_slowed_machine(await fleet.prepare(max_spend=1.00, max_hours=2), "787 of 2430 MHz")
    fleet.avoid("m", "never started")
    fleet.avoided["m"] = (time.time() - 1, "never started")  # its hour is over
    assert "slowed" in fleet.avoided_now()["m"]
    for n in range(250):  # a week of lost bids, each an avoidance of its own
        fleet.avoid(f"other-{n}", "lost", minutes=30)
    again = make_fleet(db, FakeProvider())
    again.avoid("m", "never started")  # before anything read the list back
    assert "slowed" in again.avoided_now()["m"] and again.slowed_machines["m"][0] == pytest.approx(until, abs=1)


def test_the_console_draws_a_hosts_cards():
    from pathlib import Path

    import gpm_server

    page = (Path(gpm_server.__file__).parent / "console" / "static" / "app.js").read_text()
    assert page.count("cardsHeat(") == 3 and '"avoid_slowed_machine_days"' in page
