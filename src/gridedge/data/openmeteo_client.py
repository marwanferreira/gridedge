"""Open-Meteo Previous Runs API: the same hour forecast by two different
model runs, so a revision can be reconstructed without look-ahead.

For each point and hour we store two values per variable:

    d1 : the forecast issued about one day before the valid hour
         (`<var>_previous_day1`), the information a day-ahead forecast had
    d0 : the latest run available before the valid hour (`<var>`), the
         information a near-delivery nowcast has

Both are archived forecasts, never observations. Archive starts January
2024 for the ICON-based "best match" models, so this layer covers 2024-09
to 2026-09 only.

| series     | variant           | unit |
|------------|-------------------|------|
| wx_wind100 | <point>|d0 or d1  | m/s  |
| wx_swrad   | <point>|d0 or d1  | W/m2 |
| wx_temp2m  | <point>|d0 or d1  | degC |
"""

from __future__ import annotations

import logging
import time

import pandas as pd
import requests

from gridedge.data.openmeteo_locations import POINTS, Point
from gridedge.data.schema import Kind, tidy

log = logging.getLogger(__name__)

SOURCE = "open-meteo"
URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
MODEL = "icon_seamless"
VARS = {
    "wx_wind100": ("wind_speed_100m", "m/s", 1 / 3.6),  # API gives km/h
    "wx_swrad": ("shortwave_radiation", "W/m2", 1.0),
    "wx_temp2m": ("temperature_2m", "degC", 1.0),
}
ARCHIVE_START = pd.Timestamp("2024-01-01", tz="UTC")


class OpenMeteoClient:
    def __init__(self, session: requests.Session | None = None, pause_s: float = 0.5):
        self._session = session or requests.Session()
        self._pause_s = pause_s

    def pull_point(self, point: Point, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        start = max(start, ARCHIVE_START)
        if start >= end:
            return pd.DataFrame()
        frames = []
        for s, e in _year_chunks(start, end):
            body = self._get(point, s, e)
            h = body.get("hourly", {})
            if not h.get("time"):
                log.warning("No data for %s %s..%s", point.name, s.date(), e.date())
                continue
            idx = pd.to_datetime(h["time"], utc=True)
            for series, (api_var, unit, scale) in VARS.items():
                for lead, key in (("d0", api_var), ("d1", f"{api_var}_previous_day1")):
                    vals = pd.Series(h.get(key), index=idx, dtype=float) * scale
                    frames.append(
                        tidy(
                            vals,
                            series=series,
                            unit=unit,
                            source=SOURCE,
                            kind=Kind.ARCHIVED_FORECAST,
                            variant=f"{point.name}|{lead}",
                        )
                    )
            time.sleep(self._pause_s)
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True)
        return out[(out["ts_utc"] >= start) & (out["ts_utc"] < end)].reset_index(drop=True)

    def pull_all(
        self, start: pd.Timestamp, end: pd.Timestamp, points: tuple[Point, ...] = POINTS
    ) -> pd.DataFrame:
        return pd.concat([self.pull_point(p, start, end) for p in points], ignore_index=True)

    def _get(self, point: Point, s: pd.Timestamp, e: pd.Timestamp, attempts: int = 4) -> dict:
        hourly = []
        for api_var, _, _ in VARS.values():
            hourly += [api_var, f"{api_var}_previous_day1"]
        params = dict(
            latitude=point.lat,
            longitude=point.lon,
            hourly=",".join(hourly),
            start_date=s.strftime("%Y-%m-%d"),
            end_date=(e - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            timezone="UTC",
            models=MODEL,
        )
        delay = 2.0
        for i in range(attempts):
            r = self._session.get(URL, params=params, timeout=180)
            if r.status_code == 200:
                return r.json()
            if i == attempts - 1:
                r.raise_for_status()
            log.warning("Retry %d for %s (%s)", i + 1, point.name, r.status_code)
            time.sleep(delay)
            delay *= 2
        return {}


def _year_chunks(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    edges = [start]
    y = start.year + 1
    while pd.Timestamp(f"{y}-01-01", tz="UTC") < end:
        edges.append(pd.Timestamp(f"{y}-01-01", tz="UTC"))
        y += 1
    edges.append(end)
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
