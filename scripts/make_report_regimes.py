"""Regime search report: where is the carry edge concentrated?

Usage:
    uv run python scripts/make_report_regimes.py
Writes reports/phase2_regimes.html and prints the tables.
"""

from __future__ import annotations

import pandas as pd

from gridedge.config import ROOT
from gridedge.desk.policies import AlwaysCarry, AlwaysCover, Oracle
from gridedge.desk.portfolio import Portfolio
from gridedge.desk.replay import run, summary
from gridedge.study.charts import fig_regimes, write_html
from gridedge.study.regimes import BigErrorCarry, CalendarCells, calendar_cells, scarcity_breakdown

OUT = ROOT / "reports"


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")

    cells70 = calendar_cells(df, hi=0.70)
    cells65 = calendar_cells(df, hi=0.65)
    print(
        f"Cells with a call at 70%: {(cells70['call'] != 0).sum()} of {len(cells70)};  at 65%: {(cells65['call'] != 0).sum()}"
    )

    pf = Portfolio(150.0, 50.0)
    policies = [
        AlwaysCover(),
        AlwaysCarry(),
        CalendarCells(cells70, "cells_70"),
        CalendarCells(cells65, "cells_65"),
        BigErrorCarry(df["err_total"], 2000.0, "big_error_2gw_carry"),
        BigErrorCarry(df["err_total"], 4000.0, "big_error_4gw_carry"),
        Oracle(),
    ]
    led = run(df, pf, policies, cost_eur_mwh=1.0)
    summ = summary(led, policies)
    print("\n=== Gain versus always covering, by regime policy ===")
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

    sc = scarcity_breakdown(led, df["m3"])
    print("\n=== Scarcity (module 3 fired) ===")
    print(sc.to_string())

    OUT.mkdir(exist_ok=True)
    fig = fig_regimes(summ, sc, [p.name for p in policies if p.name != "always_cover"])
    out = OUT / "phase2_regimes.html"
    write_html(fig, out)
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
