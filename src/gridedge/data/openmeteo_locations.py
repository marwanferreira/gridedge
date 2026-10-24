"""Representative weather points for the German wind and solar fleet.

Twelve points chosen to span the main capacity clusters. Weights are rough
shares of installed capacity near each point, normalised separately for wind
and solar. They are used to aggregate point forecasts into one national
weather index per variable; precision only matters for the aggregation,
and the revision signal is a difference of two runs at the same points, so
weight errors largely cancel.

Sources for the clusters: BNetzA Marktstammdatenregister regional
distributions (wind: north and north-east, offshore North Sea and Baltic;
solar: Bavaria, Baden-Wuerttemberg, then east and north-west).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    name: str
    lat: float
    lon: float
    w_wind: float  # share of national wind capacity represented
    w_solar: float  # share of national solar capacity represented


POINTS: tuple[Point, ...] = (
    Point("north_sea_offshore", 54.20, 7.00, 0.12, 0.00),
    Point("baltic_offshore", 54.60, 13.20, 0.04, 0.00),
    Point("husum", 54.48, 9.05, 0.12, 0.03),
    Point("emden", 53.37, 7.21, 0.12, 0.04),
    Point("rostock", 54.09, 12.14, 0.08, 0.03),
    Point("hannover", 52.37, 9.73, 0.10, 0.07),
    Point("berlin_brandenburg", 52.52, 13.40, 0.12, 0.10),
    Point("leipzig", 51.34, 12.37, 0.08, 0.10),
    Point("kassel", 51.31, 9.49, 0.08, 0.08),
    Point("stuttgart", 48.78, 9.18, 0.04, 0.15),
    Point("munich", 48.14, 11.58, 0.05, 0.25),
    Point("freiburg", 47.99, 7.85, 0.05, 0.15),
)


def _check() -> None:
    sw = sum(p.w_wind for p in POINTS)
    ss = sum(p.w_solar for p in POINTS)
    assert abs(sw - 1.0) < 1e-9 and abs(ss - 1.0) < 1e-9, (sw, ss)


_check()
