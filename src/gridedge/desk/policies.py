"""Decision policies for one delivery period.

A policy sees only ex-ante information for the period (calendar, day-ahead
forecast level, and optionally a model probability that the system will be
short) plus the sign of the desk's own expected deviation, and returns
whether to COVER the deviation intraday or CARRY it to imbalance.

Nothing here may read the realised system balance, reBAP, or ID-AEP.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

COVER, CARRY = "cover", "carry"


@dataclass(frozen=True)
class AlwaysCover:
    name: str = "always_cover"

    def decide(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(COVER, index=df.index, name=self.name)


@dataclass(frozen=True)
class AlwaysCarry:
    name: str = "always_carry"

    def decide(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(CARRY, index=df.index, name=self.name)


@dataclass(frozen=True)
class ModelCarry:
    """Carry only when the ex-ante model says the system is likely on the
    desk's side. Long desk (positive deviation) wants a short system
    (P(short) > band); short desk wants a long system (P(short) < 1 - band).
    `p_short` must be an ex-ante probability series aligned to df.index."""

    p_short: pd.Series
    band: float = 0.6
    name: str = "model_carry"

    def decide(self, df: pd.DataFrame) -> pd.Series:
        p = self.p_short.reindex(df.index)
        dev = df["deviation_mwh"]
        carry = ((dev > 0) & (p > self.band)) | ((dev < 0) & (p < 1 - self.band))
        return pd.Series(np.where(carry, CARRY, COVER), index=df.index, name=self.name)


@dataclass(frozen=True)
class Oracle:
    """Carries exactly when it pays. Not a policy anyone can run; it is the
    ceiling that bounds every other policy."""

    name: str = "oracle"

    def decide(self, df: pd.DataFrame) -> pd.Series:
        gain = df["deviation_mwh"] * df["spread"]
        return pd.Series(np.where(gain > 0, CARRY, COVER), index=df.index, name=self.name)
