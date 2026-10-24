"""Build the per-quarter-hour analysis frame from the tidy store.

One row per 15-minute delivery period. Column groups:

- Renewables (MW): day-ahead forecast and actual per technology, totals,
  and the forecast error  err = actual - forecast. Positive error means more
  renewable output than the market planned for, which pushes the system long.
- System (MW): GCC balance (sum of the four control areas). Positive means
  the system is short (under-supplied), per the TSO convention.
- Prices (EUR/MWh): reBAP, ID-AEP, modules 1 and 2, the spread
  reBAP - ID-AEP, and the documented module-2 penalty implied by the live
  system balance.
- Calendar: local hour, month, year, weekend flag, day-ahead resolution flag.

Every price column keeps its epistemic status from the store: reBAP, ID-AEP
and modules are observed settlement outcomes. The forecast is an archived
forecast. Nothing here is a model estimate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gridedge.config import DA_15MIN_START, LOCAL_TZ
from gridedge.data.store import Store

TECHS = ("Wind Onshore", "Wind Offshore", "Solar")


def build_features(
    store: Store, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None
) -> pd.DataFrame:
    fc = store.read("res_forecast_da", start, end, source="smard")
    ac = store.read("generation_actual", start, end, source="smard")
    gcc = store.read("system_balance", start, end)
    rb = store.read("rebap", start, end)
    ia = store.read("id_aep", start, end)
    am = store.read("aep_modules", start, end)

    df = pd.DataFrame(index=fc.index.union(ac.index).union(rb.index))
    for t in TECHS:
        df[f"fc_{_slug(t)}"] = fc.get(t)
        df[f"ac_{_slug(t)}"] = ac.get(t)
    df["fc_wind"] = df["fc_wind_onshore"] + df["fc_wind_offshore"]
    df["ac_wind"] = df["ac_wind_onshore"] + df["ac_wind_offshore"]
    df["fc_total"] = df["fc_wind"] + df["fc_solar"]
    df["ac_total"] = df["ac_wind"] + df["ac_solar"]
    df["err_wind"] = df["ac_wind"] - df["fc_wind"]
    df["err_solar"] = df["ac_solar"] - df["fc_solar"]
    df["err_total"] = df["ac_total"] - df["fc_total"]

    df["gcc"] = gcc.sum(axis=1, min_count=1)
    df["gcc_sign"] = np.sign(df["gcc"]).astype("Int8")

    df["rebap"] = rb.get("long")
    df["id_aep"] = ia.iloc[:, 0] if len(ia.columns) else np.nan
    df["m1"] = am.get("m1")
    df["m2"] = am.get("m2")
    df["m3"] = am.get("m3")
    df["spread"] = df["rebap"] - df["id_aep"]
    df["m2_penalty"] = module2_penalty(df["id_aep"], df["gcc"])
    df["m2_binding"] = (df["rebap"].round(2) == df["m2"].round(2)).astype("boolean")

    local = df.index.tz_convert(LOCAL_TZ)
    df["hour"] = local.hour
    df["month"] = local.month
    df["year"] = local.year
    df["weekend"] = local.dayofweek >= 5
    df["da_resolution"] = np.where(df.index >= DA_15MIN_START, "PT15M", "PT60M")
    df.index.name = "ts_utc"
    return df


def module2_penalty(id_aep: pd.Series, gcc: pd.Series) -> pd.Series:
    """Documented module-2 minimum distance, signed in the direction that
    penalises whoever worsened the imbalance. 500 MW = 125 MWh per quarter-hour.
    Reference: reBAP model description since 1 Nov 2023, formula 3."""
    f = np.minimum(500.0, gcc.abs()) / 500.0
    dist = np.maximum(10.0 * f, id_aep.abs() * 0.25 * f)
    return dist * np.sign(gcc)


def _slug(tech: str) -> str:
    return tech.lower().replace(" ", "_")
