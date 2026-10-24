"""Chronological replay of the desk's cover-or-carry decision.

Accounting per quarter-hour, for a deviation d (MWh, positive = long):

    cover : trade d at the intraday reference price.  cash = d x ID-AEP - |d| x cost
    carry : settle d as imbalance at reBAP.            cash = d x reBAP

The day-ahead sale is common to both and cancels, so the ledger carries only
the decision-relevant cash. The gain from carrying rather than covering is

    gain = d x (reBAP - ID-AEP) + |d| x cost = d x spread + |d| x cost

Prices are labelled by their epistemic status: reBAP is an observed
settlement price, ID-AEP is a model estimate of the cover price (a
near-delivery VWAP index, not an executable quote), and `cost_eur_mwh` is a
simulated execution cost on top of it.

The replay assumes the desk knows its deviation when it decides, i.e. the
near-delivery forecast equals the outturn. That flatters COVER slightly
(real covering leaves a residual) and is stated in the docs.
"""

from __future__ import annotations

import pandas as pd

from gridedge.desk.policies import CARRY
from gridedge.desk.portfolio import Portfolio, portfolio_series


def run(
    df: pd.DataFrame,
    pf: Portfolio,
    policies: list,
    cost_eur_mwh: float = 1.0,
) -> pd.DataFrame:
    """Return a ledger with one row per period and, per policy, the decision
    and the gain versus always covering (EUR)."""
    d = df.dropna(
        subset=["spread", "fc_wind_onshore", "ac_wind_onshore", "fc_solar", "ac_solar"]
    ).copy()
    ps = portfolio_series(d, pf)
    led = pd.concat([d[["year", "month", "hour", "rebap", "id_aep", "spread", "gcc"]], ps], axis=1)
    led["carry_gain_eur"] = (
        led["deviation_mwh"] * led["spread"] + led["deviation_mwh"].abs() * cost_eur_mwh
    )
    for pol in policies:
        dec = pol.decide(led)
        led[f"dec_{pol.name}"] = dec
        led[f"gain_{pol.name}"] = led["carry_gain_eur"].where(dec == CARRY, 0.0)
    return led


def summary(led: pd.DataFrame, policies: list) -> pd.DataFrame:
    rows = []
    abs_dev = led["deviation_mwh"].abs()
    for pol in policies:
        g = led[f"gain_{pol.name}"]
        carried = led[f"dec_{pol.name}"] == CARRY
        for year, idx in led.groupby("year").groups.items():
            gy, cy, ay = g.loc[idx], carried.loc[idx], abs_dev.loc[idx]
            daily = gy.groupby(gy.index.tz_convert("Europe/Berlin").date).sum()
            rows.append(
                {
                    "policy": pol.name,
                    "year": year,
                    "gain_vs_cover_keur": gy.sum() / 1e3,
                    "per_mwh_deviation": gy.sum() / ay.sum() if ay.sum() else 0.0,
                    "share_carried": cy.mean(),
                    "hit_rate": (gy[cy] > 0).mean() if cy.any() else float("nan"),
                    "worst_day_keur": daily.min() / 1e3,
                    "best_day_keur": daily.max() / 1e3,
                    "worst_qh_keur": gy.min() / 1e3,
                }
            )
    return pd.DataFrame(rows).set_index(["policy", "year"])


def daily_cumulative(led: pd.DataFrame, policies: list) -> pd.DataFrame:
    day = led.index.tz_convert("Europe/Berlin").normalize()
    out = pd.DataFrame({pol.name: led[f"gain_{pol.name}"].groupby(day).sum() for pol in policies})
    return out.cumsum() / 1e3
