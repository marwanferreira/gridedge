"""Phase 2 report: baseline predictability of the system sign and its value.

Usage:
    uv run python scripts/make_report_phase2.py
Writes reports/phase2_baseline.html and prints the evaluation tables.
"""

from __future__ import annotations

import pandas as pd

from gridedge.config import ROOT
from gridedge.study import baseline as bl
from gridedge.study.charts import fig_phase2, write_html

OUT = ROOT / "reports"


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda v: f"{v:,.3f}")

    results = {}
    preds = {}
    for name, with_error in (("calendar", False), ("error", True)):
        fr = bl.fit(df, name, with_error)
        p = bl.predict(fr, df)
        preds[name] = p
        results[name] = bl.evaluate(df, p)
        print(f"\n=== {name} model (fit 2023-24, {fr.train_rows:,} rows) ===")
        cols = [
            "n",
            "base_rate",
            "accuracy",
            "auc",
            "brier",
            "call_share_0.6",
            "hit_rate_0.6",
            "value_eur_mwh_0.6",
            "call_share_0.7",
            "hit_rate_0.7",
            "value_eur_mwh_0.7",
        ]
        print(results[name][cols].to_string())

    OUT.mkdir(exist_ok=True)
    fig = fig_phase2(df, preds, results)
    out = OUT / "phase2_baseline.html"
    write_html(fig, out)
    print(f"\nwrote {out.relative_to(ROOT)}")

    print("\nCalendar-only P(system short), hour x month, 2025-26:")
    print(bl.hour_month_table(df, (2025, 2026)).round(2).to_string())


if __name__ == "__main__":
    main()
