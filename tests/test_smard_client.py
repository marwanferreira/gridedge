import pandas as pd

from gridedge.data.smard_client import SmardClient

WEEK0 = int(pd.Timestamp("2024-06-02", tz="UTC").timestamp() * 1000)  # Sunday
WEEK1 = int(pd.Timestamp("2024-06-09", tz="UTC").timestamp() * 1000)
QH = 15 * 60 * 1000


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body

    def raise_for_status(self):
        raise RuntimeError(self.status_code)


class FakeSession:
    def __init__(self):
        self.urls = []

    def get(self, url, timeout=None):
        self.urls.append(url)
        if url.endswith("index_quarterhour.json"):
            return FakeResponse(200, {"timestamps": [WEEK0, WEEK1]})
        stamp = int(url.rsplit("_", 1)[1].split(".")[0])
        series = [[stamp + i * QH, 100.0 + i] for i in range(4)]
        series[2][1] = None  # a gap
        return FakeResponse(200, {"series": series})


def test_smard_pull_converts_mwh_per_qh_to_mw_and_drops_gaps():
    c = SmardClient(session=FakeSession(), pause_s=0)
    start, end = pd.Timestamp("2024-06-09", tz="UTC"), pd.Timestamp("2024-06-09 01:00", tz="UTC")
    df = c.pull("generation_actual", "Solar", start, end)
    assert df["variant"].unique().tolist() == ["Solar"]
    assert df["unit"].iloc[0] == "MW" and df["kind"].iloc[0] == "observed"
    assert df["value"].tolist() == [400.0, 404.0, 412.0]  # x4, index 2 dropped
    assert df["ts_utc"].iloc[0] == start


def test_smard_includes_week_file_starting_before_start():
    sess = FakeSession()
    c = SmardClient(session=sess, pause_s=0)
    c.pull(
        "res_forecast_da",
        "Wind Onshore",
        pd.Timestamp("2024-06-10", tz="UTC"),
        pd.Timestamp("2024-06-11", tz="UTC"),
    )
    fetched = [u for u in sess.urls if "index" not in u]
    assert len(fetched) == 1 and fetched[0].endswith(f"123_DE_quarterhour_{WEEK1}.json")
