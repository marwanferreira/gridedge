"""Nowcast report: weather revision versus aggregate miss, system sign, and value.

Usage:
    uv run python scripts/make_report_nowcast.py
Writes reports/v2_nowcast.html and prints the tables.
"""

from __future__ import annotations

import pandas as pd

from gridedge.config import ROOT, Settings
from gridedge.data.store import Store
from gridedge.desk.policies import AlwaysCover, ModelCarry, Oracle
from gridedge.desk.portfolio import Portfolio
from gridedge.desk.replay import daily_cumulative, run, summary
from gridedge.features.weather import to_quarter_hours, weather_frame
from gridedge.study import nowcast as nc
from gridedge.study.charts import fig_nowcast, write_html

OUT = ROOT / "reports"


def main() -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    feats = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
    with Store(Settings.from_env().db_path) as st:
        wx = weather_frame(st)
    wx_qh = to_quarter_hours(wx, feats.index)
    d = nc.join(feats, wx_qh)
    print(f"joined rows: {len(d):,}  ({d.index.min().date()} .. {d.index.max().date()})")

    print("\n=== Revision versus miss, correlations by year ===")
    print(nc.revision_vs_miss(d).to_string())

    mm, params = nc.miss_model(d)
    print("\n=== OLS of aggregate miss on revisions (fit 2024) ===")
    print(params.round(2).to_string())
    print(mm.to_string())

    preds = nc.fit_sign_models(d)
    ev = nc.evaluate_sign(d, preds)
    print("\n=== System-sign models (fit 2024) ===")
    print(
        ev[
            [
                "auc",
                "call_share_0.6",
                "hit_rate_0.6",
                "value_eur_mwh_0.6",
                "call_share_0.7",
                "hit_rate_0.7",
                "value_eur_mwh_0.7",
            ]
        ].to_string()
    )

    pf = Portfolio(150.0, 50.0)
    policies = [
        AlwaysCover(),
        ModelCarry(p_short=preds["calendar"], band=0.6, name="calendar_carry"),
        ModelCarry(p_short=preds["nowcast"], band=0.6, name="nowcast_carry"),
        ModelCarry(p_short=preds["nowcast"], band=0.7, name="nowcast_carry_70"),
        Oracle(),
    ]
    led = run(d, pf, policies, cost_eur_mwh=1.0)
    summ = summary(led, policies)
    cum = daily_cumulative(led, policies)
    print("\n=== Desk replay, gain versus always covering ===")
    print(
        summ[
            [
                "gain_vs_cover_keur",
                "per_mwh_deviation",
                "share_carried",
                "hit_rate",
                "worst_day_keur",
            ]
        ].to_string()
    )

    OUT.mkdir(exist_ok=True)
    fig = fig_nowcast(d, ev, cum, [p.name for p in policies if p.name != "always_cover"])
    out = OUT / "v2_nowcast.html"
    write_html(fig, out)
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
