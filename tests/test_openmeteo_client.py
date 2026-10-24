import pandas as pd

from gridedge.data.openmeteo_client import OpenMeteoClient, _year_chunks
from gridedge.data.openmeteo_locations import POINTS


class FakeResponse:
    status_code = 200

    def __init__(self, body):
        self._body = body

    def json(self):
        return self._body


class FakeSession:
    def __init__(self):
        self.params = []

    def get(self, url, params=None, timeout=None):
        self.params.append(params)
        times = pd.date_range(params["start_date"], periods=3, freq="h", tz="UTC")
        body = {"hourly": {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in times]}}
        for v in params["hourly"].split(","):
            body["hourly"][v] = [36.0, 18.0, 0.0] if "wind" in v else [100.0, 200.0, 300.0]
        return FakeResponse(body)


def test_pull_point_converts_units_and_labels_leads():
    sess = FakeSession()
    c = OpenMeteoClient(session=sess, pause_s=0)
    df = c.pull_point(
        POINTS[2], pd.Timestamp("2024-06-10", tz="UTC"), pd.Timestamp("2024-06-11", tz="UTC")
    )
    w = df[(df["series"] == "wx_wind100") & (df["variant"] == "husum|d0")]
    assert w["value"].tolist() == [10.0, 5.0, 0.0]  # km/h -> m/s
    assert set(df["variant"]) == {"husum|d0", "husum|d1"}
    assert (df["kind"] == "archived_forecast").all()
    assert sess.params[0]["models"] == "icon_seamless"


def test_year_chunks_and_archive_floor():
    ch = _year_chunks(pd.Timestamp("2024-06-01", tz="UTC"), pd.Timestamp("2026-03-01", tz="UTC"))
    assert [(a.year, b.year) for a, b in ch] == [(2024, 2025), (2025, 2026), (2026, 2026)]
    c = OpenMeteoClient(session=FakeSession(), pause_s=0)
    df = c.pull_point(
        POINTS[0], pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2023-01-02", tz="UTC")
    )
    assert df.empty  # before the archive start, nothing is requested
