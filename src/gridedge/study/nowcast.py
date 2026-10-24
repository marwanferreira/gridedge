"""Nowcast study: does the weather revision between the day-ahead run and
the latest run predict (a) the aggregate renewable miss and (b) the sign of
the system imbalance, and (c) is that worth anything to the desk?

Information status: the revision uses two archived forecasts, both known
before delivery. The "latest run" is the most recent model run before the
valid hour, so in practice this is a 0 to 6 hour lead nowcast. The desk
would need to be trading in the last hours before delivery to use it.

Fit window 2024 (archive start), test 2025-26. The calendar-only model is
refitted on 2024 so the comparison is like for like.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from gridedge.study.baseline import auc, value_of_calls

FIT_END = pd.Timestamp("2025-01-01", tz="UTC")
REV = ["rev_wind_idx", "rev_wind3_idx", "rev_swrad_idx"]


def join(features: pd.DataFrame, wx_qh: pd.DataFrame) -> pd.DataFrame:
    d = features.join(wx_qh, how="inner")
    return d.dropna(subset=["gcc", "spread", "err_total", "fc_total", *REV])


def revision_vs_miss(d: pd.DataFrame) -> pd.DataFrame:
    """Correlation of each revision with each miss component, by year."""
    rows = []
    for y, g in d.groupby("year"):
        rows.append(
            {
                "year": y,
                "n": len(g),
                "corr(rev_swrad, err_solar)": g["rev_swrad_idx"].corr(g["err_solar"]),
                "corr(rev_wind3, err_wind)": g["rev_wind3_idx"].corr(g["err_wind"]),
                "corr(rev_wind, err_wind)": g["rev_wind_idx"].corr(g["err_wind"]),
                "corr(rev_swrad, gcc)": g["rev_swrad_idx"].corr(g["gcc"]),
                "corr(rev_wind3, gcc)": g["rev_wind3_idx"].corr(g["gcc"]),
                "corr(err_total, gcc)": g["err_total"].corr(g["gcc"]),
            }
        )
    return pd.DataFrame(rows).set_index("year")


def _design(d: pd.DataFrame, with_rev: bool) -> pd.DataFrame:
    x = pd.DataFrame(index=d.index)
    x["weekend"] = d["weekend"].astype(float)
    x["fc_total_gw"] = d["fc_total"] / 1000.0
    if with_rev:
        x["rev_wind_ms"] = d["rev_wind_idx"]
        x["rev_wind3_k"] = d["rev_wind3_idx"] / 1000.0
        x["rev_swrad_100"] = d["rev_swrad_idx"] / 100.0
        # the revision matters more when the fleet is producing: interact with level
        x["rev_swrad_x_fc"] = x["rev_swrad_100"] * x["fc_total_gw"] / 10.0
        x["rev_wind3_x_fc"] = x["rev_wind3_k"] * x["fc_total_gw"] / 10.0
    hour = pd.get_dummies(d["hour"].astype(int), prefix="h", drop_first=True, dtype=float)
    month = pd.get_dummies(d["month"].astype(int), prefix="m", drop_first=True, dtype=float)
    x = pd.concat([x, hour, month], axis=1)
    x.insert(0, "const", 1.0)
    return x


def fit_sign_models(d: pd.DataFrame) -> dict[str, pd.Series]:
    """Return P(system short) from the calendar model and the nowcast model,
    both fitted on 2024, predicted everywhere."""
    train = d[d.index < FIT_END]
    y = (train["gcc"] > 0).astype(float)
    out = {}
    for name, with_rev in (("calendar", False), ("nowcast", True)):
        xt = _design(train, with_rev)
        m = sm.Logit(y, xt).fit(disp=0, maxiter=200)
        xa = _design(d, with_rev).reindex(columns=xt.columns, fill_value=0.0)
        out[name] = pd.Series(m.predict(xa), index=d.index, name=f"p_short_{name}")
    return out


def miss_model(d: pd.DataFrame) -> pd.DataFrame:
    """OLS of the aggregate miss on the revisions, fit 2024, scored by year:
    R-squared and sign accuracy on large misses."""
    train = d[d.index < FIT_END]
    cols = ["rev_wind_idx", "rev_wind3_idx", "rev_swrad_idx"]
    xt = sm.add_constant(train[cols])
    m = sm.OLS(train["err_total"], xt).fit()
    pred = m.predict(sm.add_constant(d[cols]))
    rows = []
    for y, g in d.groupby("year"):
        p = pred.loc[g.index]
        big = g["err_total"].abs() > 2000
        rows.append(
            {
                "year": y,
                "r2": 1
                - ((g["err_total"] - p) ** 2).sum()
                / ((g["err_total"] - g["err_total"].mean()) ** 2).sum(),
                "sign_acc_all": (np.sign(p) == np.sign(g["err_total"])).mean(),
                "sign_acc_big": (np.sign(p[big]) == np.sign(g.loc[big, "err_total"])).mean(),
                "n_big": int(big.sum()),
            }
        )
    return pd.DataFrame(rows).set_index("year"), m.params


def evaluate_sign(d: pd.DataFrame, preds: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for name, p in preds.items():
        for y, g in d.groupby("year"):
            yy = (g["gcc"] > 0).astype(int)
            pp = p.loc[g.index]
            rows.append(
                {
                    "model": name,
                    "year": y,
                    "auc": auc(yy.to_numpy(), pp.to_numpy()),
                    **value_of_calls(g, pp),
                }
            )
    return pd.DataFrame(rows).set_index(["model", "year"])
