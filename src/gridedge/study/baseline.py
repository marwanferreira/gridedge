"""Baseline: how predictable is the sign of the system imbalance from
information a desk has the day before delivery?

Target: system short (GCC balance > 0) in the delivery quarter-hour.
Features known at the day-ahead stage: local hour (one-hot), month (one-hot),
weekend, the day-ahead renewable forecast level, and the day-ahead renewable
forecast error. The error is NOT known day-ahead; it is included as an
upper bound on what a perfect same-day forecast revision could add. Two
models are therefore fitted:

    calendar  : hour, month, weekend, forecast level          (truly ex-ante)
    error     : calendar + err_wind + err_solar               (perfect-foresight bound)

Fit on 2023-2024, score on 2025 onward. Logistic regression via statsmodels,
no regularisation, so coefficients stay readable.

Economic value: if the desk carries its imbalance only when the model says
the system is likely on its side, the expected gain per MWh is the mean
spread captured. We report that per year, by model and by confidence band.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from gridedge.config import IN_SAMPLE_END

CALENDAR = ["weekend", "fc_total_gw"]
ERROR = ["err_wind_gw", "err_solar_gw"]


@dataclass
class FitResult:
    name: str
    model: object
    columns: list[str]
    train_rows: int


def design(df: pd.DataFrame, with_error: bool) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    x["weekend"] = df["weekend"].astype(float)
    x["fc_total_gw"] = df["fc_total"] / 1000.0
    if with_error:
        x["err_wind_gw"] = df["err_wind"] / 1000.0
        x["err_solar_gw"] = df["err_solar"] / 1000.0
    hour = pd.get_dummies(df["hour"].astype(int), prefix="h", drop_first=True, dtype=float)
    month = pd.get_dummies(df["month"].astype(int), prefix="m", drop_first=True, dtype=float)
    x = pd.concat([x, hour, month], axis=1)
    x.insert(0, "const", 1.0)
    return x


def fit(df: pd.DataFrame, name: str, with_error: bool) -> FitResult:
    d = _clean(df)
    train = d[d.index < IN_SAMPLE_END]
    x = design(train, with_error)
    y = (train["gcc"] > 0).astype(float)
    model = sm.Logit(y, x).fit(disp=0, maxiter=200)
    return FitResult(name, model, list(x.columns), len(train))


def predict(fr: FitResult, df: pd.DataFrame) -> pd.Series:
    d = _clean(df)
    x = design(d, with_error=any(c.startswith("err_") for c in fr.columns))
    x = x.reindex(columns=fr.columns, fill_value=0.0)
    return pd.Series(fr.model.predict(x), index=d.index, name=f"p_short_{fr.name}")


def evaluate(df: pd.DataFrame, p: pd.Series) -> pd.DataFrame:
    """Per-year skill: accuracy at 0.5, AUC, Brier, and the economic value of
    acting only on confident calls."""
    d = _clean(df).join(p.rename("p"))
    y = (d["gcc"] > 0).astype(int)
    rows = []
    for year, g in d.groupby("year"):
        yy = (g["gcc"] > 0).astype(int)
        pp = g["p"]
        rows.append(
            {
                "year": year,
                "n": len(g),
                "base_rate": yy.mean(),
                "accuracy": ((pp > 0.5).astype(int) == yy).mean(),
                "auc": auc(yy.to_numpy(), pp.to_numpy()),
                "brier": ((pp - yy) ** 2).mean(),
                **value_of_calls(g, pp),
            }
        )
    out = pd.DataFrame(rows).set_index("year")
    _ = y  # keep linters calm about unused
    return out


def value_of_calls(g: pd.DataFrame, p: pd.Series, bands=(0.5, 0.6, 0.7)) -> dict:
    """If the desk is short 1 MWh and the model says P(system short) < 1-band,
    it carries (expects to be paid). If long and P > band, it carries. The
    realised value of a carried MWh is the spread in the desk's favour:
    for a long desk in a short system, +spread; for a short desk in a long
    system, -spread. We report the mean favourable spread captured per
    carried MWh and the share of periods where a call was made."""
    out = {}
    s = g["spread"]
    for b in bands:
        long_call = p > b  # expect system short: a long desk should carry
        short_call = p < 1 - b  # expect system long: a short desk should carry
        captured = pd.concat([s[long_call], -s[short_call]])
        out[f"call_share_{b:.1f}"] = (long_call | short_call).mean()
        out[f"value_eur_mwh_{b:.1f}"] = captured.mean() if len(captured) else np.nan
        out[f"hit_rate_{b:.1f}"] = (captured > 0).mean() if len(captured) else np.nan
    return out


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney), no sklearn."""
    order = np.argsort(p)
    ranks = np.empty(len(p), dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def calibration(df: pd.DataFrame, p: pd.Series, bins: int = 10) -> pd.DataFrame:
    d = _clean(df).join(p.rename("p"))
    d["bin"] = pd.cut(d["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    g = d.groupby(["year", "bin"], observed=True)
    out = pd.DataFrame(
        {"n": g.size(), "p_mean": g["p"].mean(), "freq": g["gcc"].apply(lambda s: (s > 0).mean())}
    )
    return out.reset_index()


def hour_month_table(df: pd.DataFrame, years: tuple[int, ...] | None = None) -> pd.DataFrame:
    d = _clean(df)
    if years:
        d = d[d["year"].isin(years)]
    return d.pivot_table(
        index="hour", columns="month", values="gcc", aggfunc=lambda s: (s > 0).mean()
    )


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(subset=["gcc", "spread", "fc_total", "err_wind", "err_solar"])
