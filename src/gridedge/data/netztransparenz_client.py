"""Netztransparenz WebAPI pulls (German TSOs), normalised to the tidy schema.

Auth is OAuth2 client credentials; the token lives one hour. Responses are
semicolon-separated CSV with German decimal commas and UTC timestamps.

| series           | kind      | endpoint                                            |
|------------------|-----------|-----------------------------------------------------|
| rebap            | observed  | NrvSaldo/reBAP/Qualitaetsgesichert  (Format 9)      |
| id_aep           | observed  | IdAep                               (Format 13)     |
| system_balance   | observed  | NrvSaldo/RZSaldo/Qualitaetsgesichert (Format 8)     |
| aep_modules      | observed  | NrvSaldo/AEPModule/Qualitaetsgesichert (Format 10)  |
| tso_forecast_*   | archived_forecast | prognose/Wind, prognose/Solar (Format 1)  |
| tso_actual_*     | observed  | hochrechnung/Wind, hochrechnung/Solar (Format 1)     |

Reference: WebAPI documentation v1.21 (17 Feb 2026).
"""

from __future__ import annotations

import io
import logging
import time
from dataclasses import dataclass

import pandas as pd
import requests

from gridedge.config import month_chunks
from gridedge.data.schema import Kind, tidy

log = logging.getLogger(__name__)

SOURCE = "netztransparenz"
BASE_URL = "https://ds.netztransparenz.de/api/v1/data"
TOKEN_URL = "https://identity.netztransparenz.de/users/connect/token"


@dataclass
class _Token:
    value: str
    expires_at: float


class NetztransparenzClient:
    def __init__(
        self,
        client_id: str,
        client_secret: str,
        session: requests.Session | None = None,
        pause_s: float = 0.2,
    ):
        self._id = client_id
        self._secret = client_secret
        self._session = session or requests.Session()
        self._pause_s = pause_s
        self._token: _Token | None = None

    # ---- public pulls -------------------------------------------------------

    def rebap(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Uniform imbalance price. Format 9 has two columns (short/long);
        they are identical outside capacity-reserve events. Keep both as
        variants so any asymmetry is visible rather than hidden."""
        df = self._get_csv("NrvSaldo/reBAP/Qualitaetsgesichert", start, end)
        wide = _parse_standard(
            df, value_cols={"reBAP unterdeckt": "short", "reBAP ueberdeckt": "long"}
        )
        return _clip(
            tidy(wide, series="rebap", unit="EUR/MWh", source=SOURCE, kind=Kind.OBSERVED),
            start,
            end,
        )

    def id_aep(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Intraday price index used inside the imbalance price formula.
        Undefined (missing rows) when fewer than 500 MW traded."""
        df = self._get_csv("IdAep", start, end)
        s = _parse_id_aep(df)
        return _clip(
            tidy(s, series="id_aep", unit="EUR/MWh", source=SOURCE, kind=Kind.OBSERVED), start, end
        )

    def system_balance(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Control-area balances (RZ-Saldo), one variant per TSO. Positive =
        area short. Sum across variants gives the GCC balance that sets the
        reBAP sign."""
        df = self._get_csv("NrvSaldo/RZSaldo/Qualitaetsgesichert", start, end)
        wide = _parse_standard(
            df,
            value_cols={
                "50Hertz": "50Hertz",
                "Amprion": "Amprion",
                "TenneT TSO": "TenneT",
                "TransnetBW": "TransnetBW",
            },
        )
        return _clip(
            tidy(wide, series="system_balance", unit="MW", source=SOURCE, kind=Kind.OBSERVED),
            start,
            end,
        )

    def aep_modules(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        df = self._get_csv("NrvSaldo/AEPModule/Qualitaetsgesichert", start, end)
        wide = _parse_standard(
            df, value_cols={"AEP Modul 1": "m1", "AEP Modul 2": "m2", "AEP Modul 3": "m3"}
        )
        return _clip(
            tidy(wide, series="aep_modules", unit="EUR/MWh", source=SOURCE, kind=Kind.OBSERVED),
            start,
            end,
        )

    def tso_forecast(self, tech: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """TSO wind or solar forecast, one variant per control area. `tech` is
        "Wind" or "Solar". Publication time is not stated by the API; treat
        as the day-ahead TSO forecast until verified."""
        df = self._get_csv(f"prognose/{tech}", start, end)
        wide = _parse_format1(df)
        return _clip(
            tidy(
                wide,
                series=f"tso_forecast_{tech.lower()}",
                unit="MW",
                source=SOURCE,
                kind=Kind.ARCHIVED_FORECAST,
            ),
            start,
            end,
        )

    def tso_actual(self, tech: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """TSO extrapolated actual (Hochrechnung) wind or solar, per control area."""
        df = self._get_csv(f"hochrechnung/{tech}", start, end)
        wide = _parse_format1(df)
        return _clip(
            tidy(
                wide,
                series=f"tso_actual_{tech.lower()}",
                unit="MW",
                source=SOURCE,
                kind=Kind.OBSERVED,
            ),
            start,
            end,
        )

    # ---- transport ----------------------------------------------------------

    def _get_csv(self, endpoint: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        frames = []
        for s, e in month_chunks(start, end):
            text = self._get_text(endpoint, s, e)
            if not text.strip():
                log.warning("Empty response for %s %s", endpoint, f"{s:%Y-%m}")
                continue
            frames.append(pd.read_csv(io.StringIO(text), sep=";", dtype=str))
            time.sleep(self._pause_s)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def _get_text(
        self, endpoint: str, start: pd.Timestamp, end: pd.Timestamp, attempts: int = 4
    ) -> str:
        # Dates are path segments: /api/v1/data/{data}/{product}/{dateFrom}/{dateTo}
        url = f"{BASE_URL}/{endpoint}/{_iso(start)}/{_iso(end)}"
        params = None
        delay = 2.0
        for i in range(attempts):
            headers = {"Authorization": f"Bearer {self._access_token()}"}
            resp = self._session.get(url, params=params, headers=headers, timeout=60)
            if resp.status_code == 200:
                return resp.text
            if resp.status_code == 401:
                self._token = None  # force refresh
            if i == attempts - 1:
                resp.raise_for_status()
            log.warning("Retry %d for %s (%s)", i + 1, endpoint, resp.status_code)
            time.sleep(delay)
            delay *= 2
        return ""

    def _access_token(self) -> str:
        if self._token and self._token.expires_at > time.time() + 60:
            return self._token.value
        resp = self._session.post(
            TOKEN_URL,
            data={
                "grant_type": "client_credentials",
                "client_id": self._id,
                "client_secret": self._secret,
            },
            timeout=30,
        )
        resp.raise_for_status()
        body = resp.json()
        self._token = _Token(
            body["access_token"], time.time() + float(body.get("expires_in", 3600))
        )
        return self._token.value


# ---- parsing ----------------------------------------------------------------


def _iso(ts: pd.Timestamp) -> str:
    return ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S")


def _num(col: pd.Series) -> pd.Series:
    return pd.to_numeric(
        col.str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce"
    )


def _parse_standard(df: pd.DataFrame, *, value_cols: dict[str, str]) -> pd.DataFrame:
    """Formats 8, 9, 10: Datum;Zeitzone;von;bis;...;<values>. Dates dd.MM.yyyy."""
    if df.empty:
        return pd.DataFrame(columns=list(value_cols.values()), index=pd.DatetimeIndex([], tz="UTC"))
    assert (df["Zeitzone"] == "UTC").all(), "Expected UTC timestamps"
    ts = pd.to_datetime(df["Datum"] + " " + df["von"], format="%d.%m.%Y %H:%M", utc=True)
    out = pd.DataFrame(
        {new: _num(df[old]).to_numpy() for old, new in value_cols.items() if old in df.columns},
        index=ts,
    )
    out.index.name = "ts_utc"
    return out[~out.index.duplicated(keep="last")].sort_index()


def _parse_id_aep(df: pd.DataFrame) -> pd.Series:
    """Format 13: Datum von;(Uhrzeit) von;Zeitzone;(Uhrzeit) bis;Zeitzone;ID AEP in €/MWh."""
    if df.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    cols = list(df.columns)
    date_c, time_c, tz_c, val_c = cols[0], cols[1], cols[2], cols[-1]
    assert (df[tz_c] == "UTC").all(), "Expected UTC timestamps"
    ts = pd.to_datetime(df[date_c] + " " + df[time_c], format="%Y-%m-%d %H:%M", utc=True)
    s = pd.Series(_num(df[val_c]).values, index=ts, name="value")
    s.index.name = "ts_utc"
    return s[~s.index.duplicated(keep="last")].sort_index()


def _parse_format1(df: pd.DataFrame) -> pd.DataFrame:
    """Format 1: Datum;von;Zeitzone von;bis;Zeitzone bis;<TSO> (MW)... Dates yyyy-MM-dd."""
    if df.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))
    cols = list(df.columns)
    assert (df[cols[2]] == "UTC").all(), "Expected UTC timestamps"
    ts = pd.to_datetime(df[cols[0]] + " " + df[cols[1]], format="%Y-%m-%d %H:%M", utc=True)
    value_cols = [c for c in cols[5:]]
    names = {c: c.replace(" (MW)", "").replace(" TSO", "").strip() for c in value_cols}
    out = pd.DataFrame({names[c]: _num(df[c]).to_numpy() for c in value_cols}, index=ts)
    out.index.name = "ts_utc"
    return out[~out.index.duplicated(keep="last")].sort_index()


def _clip(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return df[(df["ts_utc"] >= start) & (df["ts_utc"] < end)].reset_index(drop=True)
