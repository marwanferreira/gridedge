"""The toy desk's physical portfolio.

A wind and solar portfolio whose output is modelled as a fixed share of the
national fleet: portfolio MW = national MW x (portfolio capacity / installed
national capacity). This assumes the portfolio's forecast error is perfectly
correlated with the national error, which overstates how predictable the
portfolio's own deviation is from national data. It is the right first
approximation for a decision study and is flagged in the docs.

Installed capacity is approximate, end of year, from BNetzA/Marktstammdaten-
register public figures, interpolated within the year. Precision here only
scales the portfolio's MWh; it does not change the sign of any decision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Approximate installed capacity in Germany, GW, at 31 December of each year.
INSTALLED_GW = pd.DataFrame(
    {
        "wind_onshore": {2022: 58.1, 2023: 61.1, 2024: 63.5, 2025: 66.5, 2026: 69.5},
        "wind_offshore": {2022: 8.1, 2023: 8.5, 2024: 9.2, 2025: 10.5, 2026: 12.0},
        "solar": {2022: 67.0, 2023: 82.0, 2024: 100.0, 2025: 116.0, 2026: 130.0},
    }
)


@dataclass(frozen=True)
class Portfolio:
    wind_onshore_mw: float = 150.0
    solar_mw: float = 50.0
    wind_offshore_mw: float = 0.0

    @property
    def total_mw(self) -> float:
        return self.wind_onshore_mw + self.solar_mw + self.wind_offshore_mw


def installed_mw(index: pd.DatetimeIndex, tech: str) -> pd.Series:
    """Installed national capacity (MW) at each timestamp, linear between
    year-end values."""
    years = INSTALLED_GW.index.to_numpy()
    vals = INSTALLED_GW[tech].to_numpy() * 1000.0
    t = index.tz_convert("UTC")
    frac = t.year + (t.dayofyear - 1) / 365.25
    return pd.Series(np.interp(frac, years + 1.0, vals), index=index)  # 31 Dec of year y ~ y+1.0


def portfolio_series(df: pd.DataFrame, pf: Portfolio) -> pd.DataFrame:
    """Portfolio forecast and actual (MW) and the deviation in MWh per
    quarter-hour. Positive deviation: the portfolio produced more than it sold."""
    out = pd.DataFrame(index=df.index)
    fc = pd.Series(0.0, index=df.index)
    ac = pd.Series(0.0, index=df.index)
    for tech, mw in (
        ("wind_onshore", pf.wind_onshore_mw),
        ("wind_offshore", pf.wind_offshore_mw),
        ("solar", pf.solar_mw),
    ):
        if mw <= 0:
            continue
        share = mw / installed_mw(df.index, tech)
        fc = fc + df[f"fc_{tech}"] * share
        ac = ac + df[f"ac_{tech}"] * share
    out["pf_fc_mw"] = fc
    out["pf_ac_mw"] = ac
    out["deviation_mwh"] = (ac - fc) * 0.25
    return out
