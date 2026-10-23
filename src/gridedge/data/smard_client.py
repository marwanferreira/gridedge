"""SMARD (Bundesnetzagentur) pulls: total German wind and solar, forecast and
actual, 15-minute, no authentication.

SMARD serves weekly JSON files per filter id. Values are MWh per quarter-hour;
we convert to MW (multiply by 4) so every generation series in the store has
the same unit.

| series             | variant       | kind              | filter |
|--------------------|---------------|-------------------|--------|
| res_forecast_da    | Wind Onshore  | archived_forecast | 123    |
| res_forecast_da    | Wind Offshore | archived_forecast | 3791   |
| res_forecast_da    | Solar         | archived_forecast | 125    |
| generation_actual  | Wind Onshore  | observed          | 4067   |
| generation_actual  | Wind Offshore | observed          | 1225   |
| generation_actual  | Solar         | observed          | 4068   |

The SMARD day-ahead forecast is the TSOs' day-ahead forecast, the same
information ENTSO-E publishes under article 14.1.d processType A01.
Publication time is assumed 18:00 D-1 pending ENTSO-E cross-check.
"""

from __future__ import annotations

import logging
import time

import pandas as pd
import requests

from gridedge.data.schema import Kind, tidy

log = logging.getLogger(__name__)

SOURCE = "smard"
BASE_URL = "https://www.smard.de/app/chart_data"
REGION = "DE"
RESOLUTION = "quarterhour"

FILTERS: dict[tuple[str, str], int] = {
    ("res_forecast_da", "Wind Onshore"): 123,
    ("res_forecast_da", "Wind Offshore"): 3791,
    ("res_forecast_da", "Solar"): 125,
    ("generation_actual", "Wind Onshore"): 4067,
    ("generation_actual", "Wind Offshore"): 1225,
    ("generation_actual", "Solar"): 4068,
}
KINDS = {"res_forecast_da": Kind.ARCHIVED_FORECAST, "generation_actual": Kind.OBSERVED}


class SmardClient:
    def __init__(self, session: requests.Session | None = None, pause_s: float = 0.1):
        self._session = session or requests.Session()
        self._pause_s = pause_s

    def pull(
        self, series: str, variant: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        fid = FILTERS[(series, variant)]
        weeks = self._weeks_covering(fid, start, end)
        frames = []
        for wk in weeks:
            s = self._week(fid, wk)
            if s is not None and len(s):
                frames.append(s)
            time.sleep(self._pause_s)
        if not frames:
            empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
            return tidy(
                empty, series=series, unit="MW", source=SOURCE, kind=KINDS[series], variant=variant
            )
        s = pd.concat(frames).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        s = s[(s.index >= start) & (s.index < end)] * 4.0  # MWh per quarter-hour -> MW
        return tidy(s, series=series, unit="MW", source=SOURCE, kind=KINDS[series], variant=variant)

    def pull_all(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        return pd.concat(
            [self.pull(series, variant, start, end) for (series, variant) in FILTERS],
            ignore_index=True,
        )

    # ---- transport ----------------------------------------------------------

    def _weeks_covering(self, fid: int, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
        url = f"{BASE_URL}/{fid}/{REGION}/index_{RESOLUTION}.json"
        stamps = self._get_json(url)["timestamps"]
        start_ms = int(start.tz_convert("UTC").timestamp() * 1000)
        end_ms = int(end.tz_convert("UTC").timestamp() * 1000)
        # Each file starts at its stamp and covers one week; include the file
        # that starts before `start` so the first days are not lost.
        before = [t for t in stamps if t <= start_ms]
        inside = [t for t in stamps if start_ms < t < end_ms]
        return ([before[-1]] if before else []) + inside

    def _week(self, fid: int, stamp: int) -> pd.Series | None:
        url = f"{BASE_URL}/{fid}/{REGION}/{fid}_{REGION}_{RESOLUTION}_{stamp}.json"
        body = self._get_json(url)
        pairs = [(t, v) for t, v in body.get("series", []) if v is not None]
        if not pairs:
            return None
        idx = pd.to_datetime([t for t, _ in pairs], unit="ms", utc=True)
        return pd.Series([float(v) for _, v in pairs], index=idx)

    def _get_json(self, url: str, attempts: int = 4) -> dict:
        delay = 1.0
        for i in range(attempts):
            resp = self._session.get(url, timeout=60)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 404:
                return {}
            if i == attempts - 1:
                resp.raise_for_status()
            log.warning("Retry %d for %s (%s)", i + 1, url, resp.status_code)
            time.sleep(delay)
            delay *= 2
        return {}
