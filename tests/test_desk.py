import numpy as np
import pandas as pd

from gridedge.desk.policies import CARRY, COVER, AlwaysCarry, AlwaysCover, ModelCarry, Oracle
from gridedge.desk.portfolio import Portfolio, installed_mw, portfolio_series
from gridedge.desk.replay import run, summary


def _df():
    idx = pd.date_range("2024-06-10 10:00", periods=4, freq="15min", tz="UTC")
    return pd.DataFrame(
        {
            "year": 2024,
            "month": 6,
            "hour": 12,
            "fc_wind_onshore": [20000.0] * 4,
            "ac_wind_onshore": [20000.0, 24000.0, 16000.0, 20000.0],
            "fc_wind_offshore": 0.0,
            "ac_wind_offshore": 0.0,
            "fc_solar": [30000.0] * 4,
            "ac_solar": [30000.0] * 4,
            "rebap": [100.0, 60.0, 150.0, 100.0],
            "id_aep": [100.0, 80.0, 100.0, 100.0],
            "spread": [0.0, -20.0, 50.0, 0.0],
            "gcc": [0.0, -500.0, 600.0, 0.0],
        },
        index=idx,
    )


def test_installed_capacity_interpolates_between_year_ends():
    idx = pd.DatetimeIndex([pd.Timestamp("2024-07-01", tz="UTC")])
    v = installed_mw(idx, "solar").iloc[0]
    assert 82_000 < v < 100_000


def test_portfolio_deviation_scales_national_error():
    ps = portfolio_series(_df(), Portfolio(wind_onshore_mw=150.0, solar_mw=0.0))
    # 150 MW of ~63 GW onshore: +4000 MW national surplus -> about +9.5 MW -> ~ +2.4 MWh
    assert ps["deviation_mwh"].iloc[0] == 0.0
    assert 2.0 < ps["deviation_mwh"].iloc[1] < 3.0
    assert np.isclose(ps["deviation_mwh"].iloc[2], -ps["deviation_mwh"].iloc[1])


def test_replay_gain_identity_and_policies():
    pols = [AlwaysCover(), AlwaysCarry(), Oracle()]
    led = run(_df(), Portfolio(150.0, 0.0), pols, cost_eur_mwh=0.0)
    # period 1: long desk, system long, spread -20 -> carrying loses; period 2: short desk, system short, spread +50 -> carrying loses
    assert (led["gain_always_cover"] == 0).all()
    assert led["gain_always_carry"].iloc[1] < 0 and led["gain_always_carry"].iloc[2] < 0
    assert (led["gain_oracle"] >= 0).all()
    assert list(led["dec_oracle"]) == [COVER, COVER, COVER, COVER]
    s = summary(led, pols)
    assert s.loc[("always_cover", 2024), "gain_vs_cover_keur"] == 0.0
    assert s.loc[("always_carry", 2024), "share_carried"] == 1.0


def test_model_carry_uses_only_probability_and_sign():
    df = _df()
    led = run(df, Portfolio(150.0, 0.0), [AlwaysCover()], cost_eur_mwh=0.0)
    p = pd.Series([0.5, 0.2, 0.2, 0.5], index=df.index)  # expects system LONG in periods 1,2
    dec = ModelCarry(p_short=p, band=0.6).decide(led)
    # period 1: desk long, expects long system -> cover; period 2: desk short, expects long system -> carry
    assert list(dec) == [COVER, COVER, CARRY, COVER]
