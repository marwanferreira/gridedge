"""National weather indices and their day-ahead-to-nowcast revision.

From the twelve-point Open-Meteo archive we build, per hour and per lead:

    wind_idx   capacity-weighted mean 100 m wind speed (m/s), wind weights
    wind3_idx  capacity-weighted mean of wind speed cubed, a crude power proxy
    swrad_idx  capacity-weighted mean shortwave radiation (W/m2), solar weights

and the revision  rev_* = d0 - d1 : what the latest run knows that the
day-ahead run did not. Hourly values are interpolated to 15 minutes to join
the settlement frame. Everything here is an archived forecast; no
observation enters.
"""

from __future__ import annotations

import pandas as pd

from gridedge.data.openmeteo_locations import POINTS
from gridedge.data.store import Store


def weather_frame(
    store: Store, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None
) -> pd.DataFrame:
    wind = store.read("wx_wind100", start, end, source="open-meteo")
    swr = store.read("wx_swrad", start, end, source="open-meteo")
    out = pd.DataFrame(index=wind.index.union(swr.index))
    for lead in ("d0", "d1"):
        out[f"wind_idx_{lead}"] = _weighted(wind, lead, "w_wind")
        out[f"wind3_idx_{lead}"] = _weighted(wind.pow(3), lead, "w_wind")
        out[f"swrad_idx_{lead}"] = _weighted(swr, lead, "w_solar")
    for base in ("wind_idx", "wind3_idx", "swrad_idx"):
        out[f"rev_{base}"] = out[f"{base}_d0"] - out[f"{base}_d1"]
    out.index.name = "ts_utc"
    return out


def to_quarter_hours(wx: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Interpolate hourly weather to the 15-minute settlement index. Hourly
    values are stamped at the start of the hour."""
    full = wx.reindex(wx.index.union(index)).interpolate(
        method="time", limit=4, limit_area="inside"
    )
    return full.reindex(index)


def _weighted(wide: pd.DataFrame, lead: str, weight_attr: str) -> pd.Series:
    cols = {
        f"{p.name}|{lead}": getattr(p, weight_attr)
        for p in POINTS
        if f"{p.name}|{lead}" in wide.columns
    }
    if not cols:
        return pd.Series(index=wide.index, dtype=float)
    w = pd.Series(cols)
    w = w / w.sum()
    return (wide[list(cols)] * w).sum(axis=1, min_count=1)
