import numpy as np
import pandas as pd

from gridedge.data.schema import Kind, tidy
from gridedge.data.store import Store
from gridedge.features.build import build_features, module2_penalty


def _put(store, series, source, kind, variant, values, idx):
    store.upsert(
        tidy(
            pd.Series(values, index=idx),
            series=series,
            unit="x",
            source=source,
            kind=kind,
            variant=variant,
        )
    )


def test_build_features_joins_and_derives(tmp_path):
    idx = pd.date_range("2024-06-10 00:00", periods=2, freq="15min", tz="UTC")
    with Store(tmp_path / "f.duckdb") as st:
        for v, fc, ac in (
            ("Wind Onshore", [1000, 1000], [1200, 900]),
            ("Wind Offshore", [500, 500], [500, 500]),
            ("Solar", [0, 0], [0, 0]),
        ):
            _put(st, "res_forecast_da", "smard", Kind.ARCHIVED_FORECAST, v, fc, idx)
            _put(st, "generation_actual", "smard", Kind.OBSERVED, v, ac, idx)
        for tso, vals in (
            ("50Hertz", [-300, 400]),
            ("Amprion", [-300, 200]),
            ("TenneT", [0, 0]),
            ("TransnetBW", [0, 0]),
        ):
            _put(st, "system_balance", "netztransparenz", Kind.OBSERVED, tso, vals, idx)
        _put(st, "rebap", "netztransparenz", Kind.OBSERVED, "long", [50.0, 150.0], idx)
        _put(st, "rebap", "netztransparenz", Kind.OBSERVED, "short", [50.0, 150.0], idx)
        _put(st, "id_aep", "netztransparenz", Kind.OBSERVED, "", [80.0, 100.0], idx)
        _put(st, "aep_modules", "netztransparenz", Kind.OBSERVED, "m1", [40.0, 150.0], idx)
        _put(st, "aep_modules", "netztransparenz", Kind.OBSERVED, "m2", [50.0, 125.0], idx)
        df = build_features(st)

    assert df["err_total"].tolist() == [200.0, -100.0]  # long system then short
    assert df["gcc"].tolist() == [-600.0, 600.0]
    assert df["gcc_sign"].tolist() == [-1, 1]
    assert df["spread"].tolist() == [-30.0, 50.0]
    assert df["m2_binding"].tolist() == [True, False]
    assert df["hour"].tolist() == [2, 2]  # 00:00 UTC is 02:00 Berlin in June
    assert (df["da_resolution"] == "PT60M").all()


def test_module2_penalty_matches_documented_formula():
    ia = pd.Series([100.0, 100.0, 20.0, 100.0])
    gcc = pd.Series([600.0, -250.0, 600.0, 0.0])
    out = module2_penalty(ia, gcc)
    # |gcc|>=500: max(10, 25% of 100) = 25, signed; half-way: 12.5; small ia: 10 floor; zero balance: 0
    assert np.allclose(out.tolist(), [25.0, -12.5, 10.0, 0.0])
