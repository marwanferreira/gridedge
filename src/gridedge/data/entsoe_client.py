"""ENTSO-E Transparency Platform pulls, normalised to the tidy schema.

Series pulled here, all for the DE-LU bidding zone unless noted:

| series              | kind              | ENTSO-E article / doc type         |
|---------------------|-------------------|------------------------------------|
| res_forecast_da     | archived_forecast | 14.1.d A69 processType A01 (18:00 D-1) |
| res_forecast_id     | archived_forecast | 14.1.d A69 processType A40 (08:00 D)   |
| generation_actual   | observed          | 16.1.b A75                          |
| da_price            | observed          | 12.1.d A44                          |
| imbalance_price     | observed          | 17.1.g A85, per control area        |

Variants are PSR types (Solar, Wind Onshore, Wind Offshore) where relevant.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import pandas as pd
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

from gridedge.config import BIDDING_ZONE, CONTROL_AREAS, month_chunks
from gridedge.data.schema import Kind, tidy

log = logging.getLogger(__name__)

SOURCE = "entsoe"
RES_PSR = ("B16", "B18", "B19")  # Solar, Wind Offshore, Wind Onshore


class EntsoeClient:
    """Thin wrapper that adds month chunking, retries and schema normalisation."""

    def __init__(
        self, api_key: str, client: EntsoePandasClient | None = None, pause_s: float = 0.3
    ):
        self._client = client or EntsoePandasClient(api_key=api_key)
        self._pause_s = pause_s

    # ---- public pulls -------------------------------------------------------

    def res_forecast_da(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        return self._pull(
            lambda s, e: self._client.query_wind_and_solar_forecast(
                BIDDING_ZONE, s, e, process_type="A01"
            ),
            start,
            end,
            series="res_forecast_da",
            unit="MW",
            kind=Kind.ARCHIVED_FORECAST,
        )

    def res_forecast_id(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        return self._pull(
            lambda s, e: self._client.query_intraday_wind_and_solar_forecast(BIDDING_ZONE, s, e),
            start,
            end,
            series="res_forecast_id",
            unit="MW",
            kind=Kind.ARCHIVED_FORECAST,
        )

    def generation_actual(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        def q(s, e):
            df = self._client.query_generation(BIDDING_ZONE, s, e)
            return _flatten_generation(df)

        return self._pull(q, start, end, series="generation_actual", unit="MW", kind=Kind.OBSERVED)

    def da_price(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        return self._pull(
            lambda s, e: self._client.query_day_ahead_prices(BIDDING_ZONE, s, e),
            start,
            end,
            series="da_price",
            unit="EUR/MWh",
            kind=Kind.OBSERVED,
        )

    def imbalance_price(
        self, start: pd.Timestamp, end: pd.Timestamp, control_area: str = CONTROL_AREAS[0]
    ) -> pd.DataFrame:
        """Imbalance price for one control area. Germany publishes one reBAP, so
        the four areas should agree; pull one, verify once, then trust."""

        def q(s, e):
            df = self._client.query_imbalance_prices(control_area, s, e)
            return _pick_imbalance_column(df)

        return self._pull(
            q,
            start,
            end,
            series="imbalance_price",
            unit="EUR/MWh",
            kind=Kind.OBSERVED,
            variant=control_area,
        )

    # ---- internals ----------------------------------------------------------

    def _pull(
        self,
        query: Callable[[pd.Timestamp, pd.Timestamp], pd.Series | pd.DataFrame],
        start: pd.Timestamp,
        end: pd.Timestamp,
        *,
        series: str,
        unit: str,
        kind: Kind,
        variant: str | None = None,
    ) -> pd.DataFrame:
        frames = []
        for s, e in month_chunks(start, end):
            raw = _with_retry(lambda s=s, e=e: query(s, e), what=f"{series} {s:%Y-%m}")
            if raw is None or len(raw) == 0:
                log.warning("No data for %s %s", series, f"{s:%Y-%m}")
                continue
            frames.append(
                tidy(raw, series=series, unit=unit, source=SOURCE, kind=kind, variant=variant)
            )
            time.sleep(self._pause_s)
        if not frames:
            return pd.DataFrame(
                columns=tidy(
                    pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")),
                    series=series,
                    unit=unit,
                    source=SOURCE,
                    kind=kind,
                ).columns
            )
        out = pd.concat(frames, ignore_index=True)
        return out[(out["ts_utc"] >= start) & (out["ts_utc"] < end)].reset_index(drop=True)


def _with_retry(fn: Callable[[], pd.Series | pd.DataFrame], *, what: str, attempts: int = 4):
    delay = 2.0
    for i in range(attempts):
        try:
            return fn()
        except NoMatchingDataError:
            return None
        except Exception as exc:  # network, 429, 5xx
            if i == attempts - 1:
                raise
            log.warning("Retry %d for %s after error: %s", i + 1, what, exc)
            time.sleep(delay)
            delay *= 2
    return None


def _flatten_generation(df: pd.DataFrame) -> pd.DataFrame:
    """entsoe-py returns a MultiIndex (type, Actual Aggregated/Consumption)
    when any column has consumption. Keep aggregated generation only."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.xs("Actual Aggregated", axis=1, level=1, drop_level=True)
    return df


def _pick_imbalance_column(df: pd.DataFrame) -> pd.Series:
    """entsoe-py returns long/short price columns. Germany is symmetric, so
    take the long price and assert the short one agrees where both exist."""
    cols = {c.lower(): c for c in df.columns}
    long_c = next((cols[c] for c in cols if "long" in c), None)
    short_c = next((cols[c] for c in cols if "short" in c), None)
    if long_c is None and short_c is None:
        return df.iloc[:, 0]
    if long_c is not None and short_c is not None:
        both = df[[long_c, short_c]].dropna()
        if len(both) and not (both[long_c] - both[short_c]).abs().max() < 1e-6:
            log.warning("Long and short imbalance prices differ; keeping long price.")
    return df[long_c or short_c]
