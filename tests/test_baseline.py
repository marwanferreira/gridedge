import numpy as np
import pandas as pd

from gridedge.study.baseline import auc, design, evaluate, fit, predict


def _frame(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="15min", tz="UTC")
    local = idx.tz_convert("Europe/Berlin")
    hour = local.hour
    err_solar = rng.normal(0, 2000, n)
    err_wind = rng.normal(0, 1500, n)
    # system short more likely in evening and when renewables under-deliver
    logit = 0.6 * np.isin(hour, [17, 18, 19, 20]) - 0.0004 * err_solar - 0.0002 * err_wind
    gcc = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), 300.0, -300.0)
    return pd.DataFrame(
        {
            "gcc": gcc,
            "spread": np.sign(gcc) * 20.0,
            "fc_total": rng.uniform(5000, 40000, n),
            "err_wind": err_wind,
            "err_solar": err_solar,
            "hour": hour,
            "month": local.month,
            "year": local.year,
            "weekend": local.dayofweek >= 5,
        },
        index=idx,
    )


def test_auc_is_half_for_random_and_one_for_perfect():
    y = np.array([0, 1, 0, 1])
    assert auc(y, np.array([0.1, 0.9, 0.2, 0.8])) == 1.0
    assert abs(auc(y, np.array([0.5, 0.5, 0.5, 0.5])) - 0.5) < 1e-9


def test_design_has_const_hours_months():
    x = design(_frame(200), with_error=True)
    assert x.columns[0] == "const"
    assert "h_23" in x.columns and "m_1" not in x.columns  # Jan is the dropped base month
    assert "err_solar_gw" in x.columns


def test_fit_predict_recovers_signal(tmp_path):
    df = _frame()
    fr = fit(df, "error", with_error=True)
    p = predict(fr, df)
    ev = evaluate(df, p)
    assert ev.loc[2023, "auc"] > 0.6
    assert {"call_share_0.6", "value_eur_mwh_0.6", "hit_rate_0.6"}.issubset(ev.columns)
    assert ev.loc[2023, "hit_rate_0.6"] > 0.55
