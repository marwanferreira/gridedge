"""Regime search: where, if anywhere, is the carry edge concentrated?

Three regimes, each with an explicit information status:

1. Calendar cells (EX-ANTE). Hour x month cells whose in-sample (2023-24)
   P(system short) is above `hi` or below 1-`hi`. A desk can know this the
   day before. Carry when the desk's deviation sign matches the cell's
   expected system sign.

2. Large forecast error (PERFECT-FORESIGHT DIAGNOSTIC). Periods where the
   realised day-ahead renewable error exceeds `big_mw` in absolute value.
   A renewable desk's own deviation has the same sign as the national miss,
   and the national miss pushes the system to the side that penalises that
   sign. So in a big-miss period the desk is structurally wrong-sided and
   the regime is a reason to COVER, not to carry. The policy carries in
   those periods on purpose, to measure the cost a desk avoids by covering.

3. Scarcity (EX-POST DIAGNOSTIC). Periods where module 3 fired. Shows how
   much of the oracle's prize and always-carry's losses live in the tail.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gridedge.config import IN_SAMPLE_END
from gridedge.desk.policies import CARRY, COVER


def calendar_cells(df: pd.DataFrame, hi: float = 0.70, min_n: int = 100) -> pd.DataFrame:
    """In-sample hour x month P(short) with a decision per cell:
    +1 carry when long, -1 carry when short, 0 no call."""
    d = df.dropna(subset=["gcc"])
    d = d[d.index < IN_SAMPLE_END]
    g = d.groupby(["hour", "month"])["gcc"]
    tab = pd.DataFrame({"p_short": g.apply(lambda s: (s > 0).mean()), "n": g.size()})
    tab["call"] = 0
    tab.loc[(tab["p_short"] >= hi) & (tab["n"] >= min_n), "call"] = (
        1  # expect short: a long desk carries
    )
    tab.loc[
        (tab["p_short"] <= 1 - hi) & (tab["n"] >= min_n), "call"
    ] = -1  # expect long: a short desk carries
    return tab


class CalendarCells:
    """Ex-ante policy from in-sample heatmap cells."""

    def __init__(self, cells: pd.DataFrame, name: str = "calendar_cells"):
        self.cells = cells
        self.name = name

    def decide(self, led: pd.DataFrame) -> pd.Series:
        key = pd.MultiIndex.from_arrays([led["hour"].astype(int), led["month"].astype(int)])
        call = self.cells["call"].reindex(key).fillna(0).to_numpy()
        dev = led["deviation_mwh"].to_numpy()
        carry = ((call == 1) & (dev > 0)) | ((call == -1) & (dev < 0))
        return pd.Series(np.where(carry, CARRY, COVER), index=led.index, name=self.name)


class BigErrorCarry:
    """Diagnostic: carry whenever |national error| > big_mw, regardless of
    side. Shows what a desk loses by not covering its large misses."""

    def __init__(self, err: pd.Series, big_mw: float = 2000.0, name: str = "big_error_carry"):
        self.err = err
        self.big_mw = big_mw
        self.name = name

    def decide(self, led: pd.DataFrame) -> pd.Series:
        e = self.err.reindex(led.index).to_numpy()
        carry = np.abs(e) > self.big_mw
        return pd.Series(np.where(carry, CARRY, COVER), index=led.index, name=self.name)


def scarcity_breakdown(led: pd.DataFrame, m3: pd.Series) -> pd.DataFrame:
    """Share of always-carry loss and oracle gain inside scarcity periods."""
    s = m3.reindex(led.index).fillna(0) != 0
    rows = []
    for year, g in led.groupby("year"):
        sy = s.loc[g.index]
        oracle = g["carry_gain_eur"].clip(lower=0)
        carry = g["carry_gain_eur"]
        top = oracle.nlargest(max(1, int(len(oracle) * 0.01)))
        rows.append(
            {
                "year": year,
                "top1pct_share_of_oracle": top.sum() / oracle.sum() if oracle.sum() else np.nan,
                "scarcity_periods": int(sy.sum()),
                "share_of_periods": sy.mean(),
                "oracle_gain_in_scarcity_share": oracle[sy].sum() / oracle.sum()
                if oracle.sum()
                else np.nan,
                "always_carry_gain_in_scarcity_keur": carry[sy].sum() / 1e3,
                "always_carry_gain_outside_keur": carry[~sy].sum() / 1e3,
            }
        )
    return pd.DataFrame(rows).set_index("year")
