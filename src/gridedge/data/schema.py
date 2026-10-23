"""The one tidy shape every data pull is normalised to.

Long format, one row per (timestamp, series, variant). Keeping a `kind`
column on every row is what lets the backtest refuse to mix an archived
forecast with a realised outcome.
"""

from __future__ import annotations

from enum import StrEnum

import pandas as pd


class Kind(StrEnum):
    """What a value is, epistemically. Never mix these silently."""

    OBSERVED = "observed"  # realised outcome: actual generation, settled price
    ARCHIVED_FORECAST = "archived_forecast"  # forecast as published at the time
    MODEL_ESTIMATE = "model_estimate"  # our own estimate, e.g. ID-AEP as cover price
    SIMULATED = "simulated"  # execution assumption


COLUMNS = ["ts_utc", "series", "variant", "value", "unit", "source", "kind", "pulled_at"]


def tidy(
    s: pd.Series | pd.DataFrame,
    *,
    series: str,
    unit: str,
    source: str,
    kind: Kind,
    variant: str | None = None,
    pulled_at: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Normalise a time-indexed Series or DataFrame to the long schema.

    A DataFrame's columns become the `variant` (for example PSR types).
    A Series uses the given `variant`, or "" if none.
    """
    pulled_at = pulled_at or pd.Timestamp.now(tz="UTC")
    if isinstance(s, pd.Series):
        df = s.rename("value").to_frame()
        df["variant"] = variant or ""
    else:
        df = s.stack(future_stack=True).rename("value").reset_index(level=1)
        df.columns = ["variant", "value"]
        df["variant"] = df["variant"].astype(str)
    df.index = _to_utc(df.index)
    df = df.reset_index(names="ts_utc")
    df["series"] = series
    df["unit"] = unit
    df["source"] = source
    df["kind"] = str(kind)
    df["pulled_at"] = pulled_at
    df = df.dropna(subset=["value"])
    return df[COLUMNS].sort_values(["ts_utc", "variant"]).reset_index(drop=True)


def _to_utc(idx: pd.Index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(idx)
    if idx.tz is None:
        raise ValueError("Timestamps must be timezone-aware before normalising to UTC.")
    return idx.tz_convert("UTC")
