import pandas as pd

from gridedge.data.schema import Kind, tidy
from gridedge.data.store import Store
from gridedge.features.weather import to_quarter_hours, weather_frame


def test_weather_frame_weights_and_revision(tmp_path):
    idx = pd.date_range("2024-06-10 00:00", periods=2, freq="h", tz="UTC")
    with Store(tmp_path / "w.duckdb") as st:
        for name, d0, d1 in (
            ("munich", [2.0, 4.0], [1.0, 1.0]),
            ("husum", [10.0, 8.0], [9.0, 9.0]),
        ):
            for lead, vals in (("d0", d0), ("d1", d1)):
                st.upsert(
                    tidy(
                        pd.Series(vals, index=idx),
                        series="wx_wind100",
                        unit="m/s",
                        source="open-meteo",
                        kind=Kind.ARCHIVED_FORECAST,
                        variant=f"{name}|{lead}",
                    )
                )
                st.upsert(
                    tidy(
                        pd.Series(vals, index=idx),
                        series="wx_swrad",
                        unit="W/m2",
                        source="open-meteo",
                        kind=Kind.ARCHIVED_FORECAST,
                        variant=f"{name}|{lead}",
                    )
                )
        wx = weather_frame(st)
    # wind weights: husum 0.12, munich 0.05 -> normalised 0.706 / 0.294
    assert abs(wx["wind_idx_d0"].iloc[0] - (10 * 0.12 + 2 * 0.05) / 0.17) < 1e-9
    assert abs(wx["rev_wind_idx"].iloc[1] - ((8 - 9) * 0.12 + (4 - 1) * 0.05) / 0.17) < 1e-9
    qh = to_quarter_hours(wx, pd.date_range("2024-06-10 00:00", periods=5, freq="15min", tz="UTC"))
    assert (
        len(qh) == 5
        and abs(
            qh["wind_idx_d0"].iloc[2] - (wx["wind_idx_d0"].iloc[0] + wx["wind_idx_d0"].iloc[1]) / 2
        )
        < 1e-9
    )
