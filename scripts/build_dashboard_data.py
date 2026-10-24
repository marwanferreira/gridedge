"""Precompute everything the dashboard shows into one parquet frame.

One row per quarter-hour with: market and system columns, the toy desk's
forecast, actual and deviation, the nowcast and calendar probabilities, and
per-policy decisions and gains. The app reads this file and never refits.

Usage:
    uv run python scripts/build_dashboard_data.py
"""

from __future__ import annotations

import pandas as pd

from gridedge.config import ROOT, Settings
from gridedge.data.store import Store
from gridedge.desk.policies import AlwaysCarry, AlwaysCover, ModelCarry, Oracle
from gridedge.desk.portfolio import Portfolio
from gridedge.desk.replay import run
from gridedge.features.weather import to_quarter_hours, weather_frame
from gridedge.study import baseline as bl
from gridedge.study import nowcast as nc

OUT = ROOT / "data" / "processed" / "dashboard.parquet"
KEEP = [
    "fc_wind",
    "ac_wind",
    "fc_solar",
    "ac_solar",
    "fc_total",
    "ac_total",
    "err_wind",
    "err_solar",
    "err_total",
    "gcc",
    "rebap",
    "id_aep",
    "m1",
    "m2",
    "m3",
    "spread",
    "m2_penalty",
    "hour",
    "month",
    "year",
    "weekend",
    "da_resolution",
]


def main() -> None:
    feats = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
    with Store(Settings.from_env().db_path) as st:
        wx = weather_frame(st)
    wx_qh = to_quarter_hours(wx, feats.index)

    # Ex-ante calendar model on the full window (fit 2023-24) and nowcast (fit 2024).
    cal = bl.predict(bl.fit(feats, "calendar", False), feats)
    d_now = nc.join(feats, wx_qh)
    now = nc.fit_sign_models(d_now)["nowcast"]

    df = feats[KEEP].copy()
    df["p_short_calendar"] = cal.reindex(df.index)
    df["p_short_nowcast"] = now.reindex(df.index)
    for c in (
        "rev_wind_idx",
        "rev_wind3_idx",
        "rev_swrad_idx",
        "wind_idx_d0",
        "wind_idx_d1",
        "swrad_idx_d0",
        "swrad_idx_d1",
    ):
        df[c] = wx_qh[c].reindex(df.index)

    pf = Portfolio(150.0, 50.0)
    policies = [
        AlwaysCover(),
        AlwaysCarry(),
        ModelCarry(p_short=df["p_short_calendar"], band=0.6, name="calendar_carry"),
        ModelCarry(p_short=df["p_short_nowcast"].fillna(0.5), band=0.6, name="nowcast_carry"),
        Oracle(),
    ]
    led = run(feats, pf, policies, cost_eur_mwh=1.0)
    for c in ("pf_fc_mw", "pf_ac_mw", "deviation_mwh", "carry_gain_eur"):
        df[c] = led[c].reindex(df.index)
    for p in policies:
        df[f"dec_{p.name}"] = led[f"dec_{p.name}"].reindex(df.index)
        df[f"gain_{p.name}"] = led[f"gain_{p.name}"].reindex(df.index)
    df["cover_cost_eur"] = -(df["deviation_mwh"] * df["id_aep"] - df["deviation_mwh"].abs() * 1.0)
    df["carry_cash_eur"] = df["deviation_mwh"] * df["rebap"]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT)
    print(f"wrote {OUT.relative_to(ROOT)}  rows={len(df):,}  cols={len(df.columns)}")


if __name__ == "__main__":
    main()
