"""Phase 1 report: the first chart and the headline numbers.

Usage:
    uv run python scripts/make_report_phase1.py
Writes reports/phase1_forecast_error.html and prints the summary table.
"""

from __future__ import annotations

import pandas as pd

from gridedge.config import ROOT, Settings
from gridedge.data.store import Store
from gridedge.features.build import build_features
from gridedge.study.charts import bin_by_error, fig_forecast_error_vs_system, write_html

OUT = ROOT / "reports"


def main() -> None:
    cache = ROOT / "data" / "processed" / "features.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
    else:
        with Store(Settings.from_env().db_path) as st:
            df = build_features(st)
        df.to_parquet(cache)

    OUT.mkdir(exist_ok=True)
    fig = fig_forecast_error_vs_system(df)
    out = OUT / "phase1_forecast_error.html"
    write_html(fig, out)
    print(f"wrote {out.relative_to(ROOT)}")

    b = bin_by_error(df)
    pd.set_option("display.width", 160)
    tbl = b.pivot_table(index="mid", columns="year", values="p_short", observed=True).round(2)
    print("\nP(system short) by forecast-error bin midpoint (MW) and year:")
    print(tbl.to_string())


if __name__ == "__main__":
    main()
