"""How fast a rented machine really downloads, measured — not as its offer says (D208).

An offer's download speed is the provider's figure, and live it has been far from the truth: a
machine advertised at 561 Mbps fetched from two different sources at about 20 Mbps, a
twenty-fifth of it. Everything the pool works out from that figure — when a host will serve, what
an eviction costs, which offer prepares soonest — was wrong by as much.

So each rental's download is measured while it runs (`DownloadMeter`), written to the decision
log once (`download_measured`), and read back as part of the machine history (D69). An offer is
then judged by what the pool has measured: on that machine, where it has rented it; otherwise by
how far that provider's figures have fallen short on the machines it has measured; otherwise as
advertised. Pure arithmetic — nothing here reads a provider, a host or the clock.
"""

from __future__ import annotations

import dataclasses
import statistics
from typing import Any, Iterable, Optional

#: A measurement worth keeping: at least this long, and at least this much moved. A download of a
#: few megabytes in a few seconds says more about the start of a connection than its speed.
MIN_SECONDS = 60.0
MIN_BYTES = 100e6
#: Distinct machines of a provider measured before its shortfall is applied to machines not yet tried.
MIN_FOR_A_RATIO = 3


@dataclasses.dataclass
class DownloadMeter:
    """One rental's download, as it moves: the furthest each model has got, sampled over time.

    By the furthest point each model reached, not what the last report said — a download cut and
    resumed, or a model briefly missing from a report between attempts, is still the same bytes,
    and must not read as the download starting over. Only time while something is downloading
    counts: the wait between attempts, and a model loading once its bytes are in, are not the
    link's speed, and a measurement that included them would make every machine look slow."""

    furthest: dict[str, int] = dataclasses.field(default_factory=dict)
    recent: list[tuple[float, int]] = dataclasses.field(default_factory=list)
    #: The bytes moved and the seconds spent moving them, across every stretch of downloading.
    moved: int = 0
    seconds: float = 0.0
    last: Optional[tuple[float, int]] = None
    recorded: bool = False

    def note(self, now: float, progress: dict[str, Any], window_s: float, downloading: bool = True,
             gap_s: float = 0.0) -> None:
        """Take one report: `progress` is `{tag: {"completed": bytes, ...}}`, the shape both ways
        of preparing a host write; `downloading` says whether anything is moving now. A report
        after a gap longer than the window (or `gap_s`, if longer) starts a new stretch rather than
        counting the gap."""
        for tag, entry in (progress or {}).items():
            done = int((entry or {}).get("completed") or 0)
            self.furthest[tag] = max(self.furthest.get(tag, 0), done)
        total = sum(self.furthest.values())
        if not downloading:
            self.last, self.recent = None, []
            return
        if self.last is not None and now - self.last[0] <= max(window_s, gap_s):
            self.seconds += now - self.last[0]
            self.moved += total - self.last[1]
        else:
            self.recent = []
        self.last = (now, total)
        self.recent.append((now, total))
        # The oldest sample is kept while the next one is still inside the window, so a full window
        # is ever seen at all: dropping every sample older than it left the span just short of it,
        # and a floor judged "over a full window" never fired.
        while len(self.recent) > 2 and now - self.recent[1][0] >= window_s:
            self.recent.pop(0)

    def recent_mbps(self) -> Optional[tuple[float, float]]:
        """The speed over the last window, and how long that window is — None before two samples."""
        if len(self.recent) < 2:
            return None
        (t0, b0), (t1, b1) = self.recent[0], self.recent[-1]
        return ((b1 - b0) * 8 / 1e6 / (t1 - t0), t1 - t0) if t1 > t0 else None

    def average(self) -> Optional[tuple[float, float, int]]:
        """The whole download's speed, its seconds and its bytes — None while too little has been
        seen to say."""
        if self.seconds < MIN_SECONDS or self.moved < MIN_BYTES:
            return None
        return self.moved * 8 / 1e6 / self.seconds, self.seconds, self.moved


def ratios(events: Iterable[dict[str, Any]]) -> dict[str, tuple[float, int]]:
    """By provider connection, the median of measured over advertised speed, and over how many
    distinct machines. One machine counts once — its latest measurement — so a single bad machine
    rented again and again cannot speak for the whole provider."""
    latest: dict[str, dict[str, float]] = {}
    for event in events:
        if event.get("kind") != "download_measured":
            continue
        numbers = event.get("numbers") or {}
        advertised, measured = numbers.get("advertised_mbps"), numbers.get("mbps")
        if advertised and measured is not None and float(advertised) > 0:
            machine = str(numbers.get("machine") or event.get("host_id") or "")
            latest.setdefault(str(numbers.get("connection") or ""), {})[machine] = float(measured) / float(advertised)
    return {name: (statistics.median(seen.values()), len(seen)) for name, seen in latest.items()}


def estimate(advertised: float, measured_here: Optional[float],
             shortfall: Optional[tuple[float, int]]) -> tuple[float, str]:
    """The download speed to judge an offer by, and in words what it rests on.

    Measured on this machine before: that (`measured_here` is None where the provider's machine
    identifier names a class of machines rather than one). Otherwise, with enough of this
    provider's machines measured, its advertised figure scaled by how far they fell short — never
    above the figure itself. Otherwise the figure as advertised."""
    if measured_here is not None and measured_here > 0:
        return measured_here, f"measured on this machine before ({measured_here:.0f} Mbps; advertised {advertised:.0f})"
    if shortfall is not None and shortfall[1] >= MIN_FOR_A_RATIO and advertised > 0:
        ratio = min(shortfall[0], 1.0)
        if ratio < 1.0:
            return advertised * ratio, (f"advertised {advertised:.0f} Mbps, scaled to {ratio:.0%}: what this "
                                        f"provider's machines measured, on {shortfall[1]} machines")
    return advertised, ""
