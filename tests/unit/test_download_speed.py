"""A rented machine's download speed, measured rather than taken from its offer (D208).

The evidence: a machine advertised at 561 Mbps fetched from two sources at about 20 Mbps."""

from gpm_server import download_speed, history
from gpm_server.download_speed import DownloadMeter


def test_a_download_is_measured_by_the_furthest_each_model_got_so_a_resumed_one_is_not_a_new_one():
    meter = DownloadMeter()
    meter.note(0.0, {"a": {"completed": 0}}, window_s=120)
    meter.note(60.0, {"a": {"completed": 150_000_000}}, window_s=120)
    meter.note(90.0, {}, window_s=120)  # the model missing from one report is not a restart
    meter.note(120.0, {"a": {"completed": 300_000_000}}, window_s=120)
    mbps, seconds, moved = meter.average()
    assert (round(mbps), seconds, moved) == (20, 120.0, 300_000_000)


def test_only_time_spent_downloading_counts_not_the_wait_between_attempts_nor_the_load_after():
    meter = DownloadMeter()
    meter.note(0.0, {"a": {"completed": 0}}, window_s=120)
    meter.note(60.0, {"a": {"completed": 150_000_000}}, window_s=120)
    meter.note(90.0, {"a": {"completed": 150_000_000}}, window_s=120, downloading=False)   # backing off
    meter.note(400.0, {"a": {"completed": 150_000_000}}, window_s=120)                     # resumed
    meter.note(460.0, {"a": {"completed": 300_000_000}}, window_s=120)
    meter.note(900.0, {"a": {"completed": 300_000_000}}, window_s=120, downloading=False)  # loading
    mbps, seconds, moved = meter.average()
    assert (round(mbps), seconds, moved) == (20, 120.0, 300_000_000)


def test_a_full_window_is_seen_so_a_floor_judged_over_one_can_fire():
    """Found in review: dropping every sample older than the window left the span just short of
    it, and a floor judged over a full window never fired."""
    meter = DownloadMeter()
    for second in range(0, 400, 7):
        meter.note(float(second), {"a": {"completed": second * 1000}}, window_s=120)
    mbps, window = meter.recent_mbps()
    assert window >= 120 and mbps < 1


def test_too_little_seen_says_nothing():
    meter = DownloadMeter()
    meter.note(0.0, {"a": {"completed": 0}}, window_s=120)
    meter.note(30.0, {"a": {"completed": 900_000_000}}, window_s=120)
    assert meter.average() is None, "under a minute"
    meter = DownloadMeter()
    meter.note(0.0, {"a": {"completed": 0}}, window_s=120)
    meter.note(300.0, {"a": {"completed": 50_000_000}}, window_s=120)
    assert meter.average() is None, "under 100 MB"


def test_the_recent_speed_is_over_the_window_alone():
    meter = DownloadMeter()
    meter.note(0.0, {"a": {"completed": 0}}, window_s=10)
    meter.note(5.0, {"a": {"completed": 500_000_000}}, window_s=10)   # a fast start...
    meter.note(20.0, {"a": {"completed": 500_000_000}}, window_s=10)  # ...then nothing
    meter.note(25.0, {"a": {"completed": 501_000_000}}, window_s=10)
    mbps, window = meter.recent_mbps()
    assert window == 5.0 and round(mbps, 1) == 1.6


def measured(host_id, mbps, advertised, connection="vast", machine=None):
    return {"kind": "download_measured", "host_id": host_id, "ts": 10.0, "summary": "",
            "numbers": {"mbps": mbps, "advertised_mbps": advertised, "connection": connection,
                        **({"machine": machine} if machine else {})}}


def test_a_providers_shortfall_is_the_median_of_measured_over_advertised_one_machine_once():
    events = [measured("h1", 20, 500, machine="m1"), measured("h2", 50, 500, machine="m2"),
              measured("h3", 250, 500, machine="m3"), measured("h4", 900, 1000, connection="other", machine="m4")]
    assert download_speed.ratios(events) == {"vast": (0.1, 3), "other": (0.9, 1)}
    one_bad_machine = [measured(f"h{i}", 20, 500, machine="m1") for i in range(5)]
    assert download_speed.ratios(one_bad_machine) == {"vast": (0.04, 1)}, "one machine rented five times is one"


def test_an_offer_is_judged_by_its_machine_then_its_provider_then_its_figure():
    assert download_speed.estimate(561, 20.0, (0.5, 9))[0] == 20.0
    mbps, basis = download_speed.estimate(500, None, (0.1, 3))
    assert mbps == 50 and "10%" in basis and "3 machines" in basis
    assert download_speed.estimate(500, None, (0.1, 2)) == (500, ""), "too few measured to say"
    assert download_speed.estimate(500, None, (1.4, 9)) == (500, ""), "never above the figure itself"
    assert download_speed.estimate(500, None, None) == (500, "")


def test_the_machine_history_carries_the_median_speed_measured_on_it():
    events = [
        {"kind": "rented", "host_id": "h1", "ts": 0.0, "summary": "", "numbers": {"machine": "m1", "hardware": "1x Card"}},
        measured("h1", 20, 561),
        {"kind": "rented", "host_id": "h2", "ts": 1.0, "summary": "", "numbers": {"machine": "m1", "hardware": "1x Card"}},
        measured("h2", 30, 561),
        {"kind": "rented", "host_id": "h3", "ts": 2.0, "summary": "", "numbers": {"machine": "m2", "hardware": "1x Card"}},
    ]
    records = history.build(events, [])
    assert records["m1"].download_mbps == 25.0 and records["m2"].download_mbps is None
    assert "download_measured" in history.MACHINE_EVENT_KINDS, "kept when the log is pruned"
