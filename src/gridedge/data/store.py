"""DuckDB storage for tidy series.

One table, `series`, in the long schema. Upserts are keyed on
(ts_utc, series, variant, source) so a re-pull replaces rather than
duplicates. Reads return a wide frame per series for analysis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Self

import duckdb
import pandas as pd

from gridedge.data.schema import COLUMNS

DDL = """
CREATE TABLE IF NOT EXISTS series (
    ts_utc    TIMESTAMPTZ NOT NULL,
    series    VARCHAR     NOT NULL,
    variant   VARCHAR     NOT NULL,
    value     DOUBLE,
    unit      VARCHAR,
    source    VARCHAR     NOT NULL,
    kind      VARCHAR     NOT NULL,
    pulled_at TIMESTAMPTZ,
    PRIMARY KEY (ts_utc, series, variant, source)
);
"""


class Store:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._con = duckdb.connect(str(self.path))
        self._con.execute("SET TimeZone='UTC'")
        self._con.execute(DDL)

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- write --------------------------------------------------------------

    def upsert(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        df = df[COLUMNS].copy()
        self._con.register("incoming", df)
        self._con.execute(
            "INSERT OR REPLACE INTO series SELECT ts_utc, series, variant, value, unit, source, kind, pulled_at FROM incoming"
        )
        self._con.unregister("incoming")
        return len(df)

    # ---- read ---------------------------------------------------------------

    def read(
        self,
        series: str,
        start: pd.Timestamp | None = None,
        end: pd.Timestamp | None = None,
        source: str | None = None,
    ) -> pd.DataFrame:
        """Wide frame: index ts_utc, one column per variant."""
        q = "SELECT ts_utc, variant, value FROM series WHERE series = ?"
        params: list = [series]
        if source:
            q += " AND source = ?"
            params.append(source)
        if start is not None:
            q += " AND ts_utc >= ?"
            params.append(start.tz_convert("UTC").to_pydatetime())
        if end is not None:
            q += " AND ts_utc < ?"
            params.append(end.tz_convert("UTC").to_pydatetime())
        long = self._con.execute(q, params).df()
        if long.empty:
            return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC", name="ts_utc"))
        long["ts_utc"] = pd.to_datetime(long["ts_utc"], utc=True)
        wide = long.pivot(index="ts_utc", columns="variant", values="value").sort_index()
        wide.columns.name = None
        return wide

    def coverage(self) -> pd.DataFrame:
        """What is in the store: per series and variant, first, last, row count."""
        return self._con.execute(
            """
            SELECT series, variant, source, kind,
                   min(ts_utc) AS first_ts, max(ts_utc) AS last_ts, count(*) AS rows
            FROM series GROUP BY ALL ORDER BY series, variant
            """
        ).df()
