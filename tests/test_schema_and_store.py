import pandas as pd
import pytest

from gridedge.config import month_chunks
from gridedge.data.schema import COLUMNS, Kind, tidy
from gridedge.data.store import Store


def _idx(n=4, start="2024-01-01 00:00", tz="Europe/Berlin"):
    return pd.date_range(start, periods=n, freq="15min", tz=tz)


def test_tidy_series_converts_to_utc_and_fills_columns():
    s = pd.Series([1.0, 2.0, 3.0, 4.0], index=_idx())
    df = tidy(s, series="x", unit="MW", source="t", kind=Kind.OBSERVED)
    assert list(df.columns) == COLUMNS
    assert str(df["ts_utc"].dt.tz) == "UTC"
    assert df["ts_utc"].iloc[0] == pd.Timestamp("2023-12-31 23:00", tz="UTC")
    assert (df["variant"] == "").all()
    assert (df["kind"] == "observed").all()


def test_tidy_dataframe_uses_columns_as_variants_and_drops_nan():
    df_in = pd.DataFrame({"Solar": [1.0, None], "Wind Onshore": [3.0, 4.0]}, index=_idx(2))
    df = tidy(df_in, series="x", unit="MW", source="t", kind=Kind.ARCHIVED_FORECAST)
    assert set(df["variant"]) == {"Solar", "Wind Onshore"}
    assert len(df) == 3


def test_tidy_rejects_naive_timestamps():
    s = pd.Series([1.0], index=pd.DatetimeIndex(["2024-01-01"]))
    with pytest.raises(ValueError):
        tidy(s, series="x", unit="MW", source="t", kind=Kind.OBSERVED)


def test_month_chunks_split_on_month_boundaries():
    chunks = month_chunks(
        pd.Timestamp("2024-01-15", tz="UTC"), pd.Timestamp("2024-03-10", tz="UTC")
    )
    assert [(a.date().isoformat(), b.date().isoformat()) for a, b in chunks] == [
        ("2024-01-15", "2024-02-01"),
        ("2024-02-01", "2024-03-01"),
        ("2024-03-01", "2024-03-10"),
    ]


def test_store_upsert_replaces_and_reads_wide(tmp_path):
    s = pd.Series([10.0, 20.0], index=_idx(2, tz="UTC"))
    df1 = tidy(s, series="p", unit="EUR/MWh", source="t", kind=Kind.OBSERVED, variant="a")
    df2 = tidy(s * 2, series="p", unit="EUR/MWh", source="t", kind=Kind.OBSERVED, variant="a")
    with Store(tmp_path / "t.duckdb") as st:
        assert st.upsert(df1) == 2
        assert st.upsert(df2) == 2  # same keys: replace, not duplicate
        wide = st.read("p")
        assert list(wide.columns) == ["a"]
        assert wide["a"].tolist() == [20.0, 40.0]
        cov = st.coverage()
        assert cov.loc[0, "rows"] == 2
