"""Phase 3 report: the desk replay, cover versus carry.

Usage:
    uv run python scripts/make_report_phase3.py
Writes reports/phase3_desk_replay.html and prints the per-policy summary.
"""

from __future__ import annotations

import pandas as pd

from gridedge.config import ROOT
from gridedge.desk.policies import AlwaysCarry, AlwaysCover, ModelCarry, Oracle
from gridedge.desk.portfolio import Portfolio
from gridedge.desk.replay import daily_cumulative, run, summary
from gridedge.study import baseline as bl
from gridedge.study.charts import fig_phase3, write_html

OUT = ROOT / "reports"


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")

    # Ex-ante model: calendar only, fitted 2023-24. 2023-24 rows are in-sample.
    fr = bl.fit(df, "calendar", with_error=False)
    p_short = bl.predict(fr, df)

    pf = Portfolio(wind_onshore_mw=150.0, solar_mw=50.0)
    policies = [AlwaysCover(), AlwaysCarry(), ModelCarry(p_short=p_short, band=0.6), Oracle()]
    led = run(df, pf, policies, cost_eur_mwh=1.0)
    summ = summary(led, policies)
    cum = daily_cumulative(led, policies)

    print(
        f"\nPortfolio {pf.total_mw:.0f} MW. Mean |deviation| per quarter-hour: {led['deviation_mwh'].abs().mean():.2f} MWh"
    )
    print("\n=== Gain versus always covering ===")
    print(summ.to_string())

    OUT.mkdir(exist_ok=True)
    fig = fig_phase3(cum, summ, led, [p.name for p in policies])
    out = OUT / "phase3_desk_replay.html"
    write_html(fig, out)
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
