"""Client tests against canned responses. No network."""

import pandas as pd

from gridedge.data.entsoe_client import EntsoeClient
from gridedge.data.netztransparenz_client import NetztransparenzClient

START = pd.Timestamp("2024-06-10 00:00", tz="UTC")
END = pd.Timestamp("2024-06-10 01:00", tz="UTC")


# ---- ENTSO-E ------------------------------------------------------------------


class FakeEntsoe:
    """Mimics the handful of EntsoePandasClient methods we call."""

    def __init__(self):
        self.calls = []

    def _idx(self, s, e):
        return pd.date_range(s, e, freq="15min", inclusive="left", tz="UTC").tz_convert(
            "Europe/Berlin"
        )

    def query_wind_and_solar_forecast(self, zone, s, e, psr_type=None, process_type="A01"):
        self.calls.append(("wsf", zone, process_type))
        i = self._idx(s, e)
        return pd.DataFrame({"Solar": 100.0, "Wind Onshore": 200.0, "Wind Offshore": 50.0}, index=i)

    def query_intraday_wind_and_solar_forecast(self, zone, s, e, psr_type=None):
        self.calls.append(("iwsf", zone))
        i = self._idx(s, e)
        return pd.DataFrame({"Solar": 90.0, "Wind Onshore": 230.0, "Wind Offshore": 50.0}, index=i)

    def query_generation(self, zone, s, e, psr_type=None, nett=False):
        i = self._idx(s, e)
        cols = pd.MultiIndex.from_tuples(
            [("Solar", "Actual Aggregated"), ("Solar", "Actual Consumption")]
        )
        return pd.DataFrame([[95.0, 0.0]] * len(i), index=i, columns=cols)

    def query_day_ahead_prices(self, zone, s, e, resolution=None):
        i = pd.date_range(s, e, freq="60min", inclusive="left", tz="UTC")
        return pd.Series([80.0] * len(i), index=i)

    def query_imbalance_prices(self, area, s, e, psr_type=None):
        i = self._idx(s, e)
        return pd.DataFrame({"Long": 120.0, "Short": 120.0}, index=i)


def test_entsoe_res_forecasts_are_archived_forecasts_with_psr_variants():
    fake = FakeEntsoe()
    c = EntsoeClient("k", client=fake, pause_s=0)
    da = c.res_forecast_da(START, END)
    idf = c.res_forecast_id(START, END)
    assert set(da["variant"]) == {"Solar", "Wind Onshore", "Wind Offshore"}
    assert (da["kind"] == "archived_forecast").all()
    assert len(da) == 4 * 3 and len(idf) == 4 * 3
    assert ("wsf", "DE_LU", "A01") in fake.calls and ("iwsf", "DE_LU") in fake.calls


def test_entsoe_generation_flattens_multiindex_to_aggregated():
    c = EntsoeClient("k", client=FakeEntsoe(), pause_s=0)
    g = c.generation_actual(START, END)
    assert set(g["variant"]) == {"Solar"}
    assert (g["value"] == 95.0).all() and (g["kind"] == "observed").all()


def test_entsoe_da_price_and_imbalance_price_clip_to_window():
    c = EntsoeClient("k", client=FakeEntsoe(), pause_s=0)
    p = c.da_price(START, END)
    assert len(p) == 1 and p["unit"].iloc[0] == "EUR/MWh"
    ib = c.imbalance_price(START, END)
    assert len(ib) == 4 and ib["variant"].iloc[0] == "DE_50HZ"


# ---- Netztransparenz ------------------------------------------------------------

REBAP_CSV = (
    "Datum;Zeitzone;von;bis;Datenkategorie;Datentyp;Einheit;reBAP unterdeckt;reBAP ueberdeckt\n"
    "10.06.2024;UTC;00:00;00:15;reBAP;Qualitätsgesichert;EUR/MWh;103,97;103,97\n"
    "10.06.2024;UTC;00:15;00:30;reBAP;Qualitätsgesichert;EUR/MWh;1.104,06;1.104,06\n"
)
IDAEP_CSV = (
    "Datum von;(Uhrzeit) von;Zeitzone;(Uhrzeit) bis;Zeitzone;ID AEP in €/MWh\n"
    "2024-06-10;00:00;UTC;00:15;UTC;90,30\n"
    "2024-06-10;00:30;UTC;00:45;UTC;58,48\n"
)
RZ_CSV = (
    "Datum;Zeitzone;von;bis;Datenkategorie;Datentyp;Einheit;50Hertz;Amprion;TenneT TSO;TransnetBW\n"
    "10.06.2024;UTC;00:00;00:15;RZ-Saldo;Qualitätsgesichert;MW;1053,724;-341,042;74,531;-211,908\n"
)


class FakeResponse:
    def __init__(self, status=200, text="", json_body=None):
        self.status_code, self.text, self._json = status, text, json_body

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    def __init__(self, routes):
        self.routes, self.posts, self.gets = routes, 0, []

    def post(self, url, data=None, timeout=None):
        self.posts += 1
        return FakeResponse(json_body={"access_token": "tok", "expires_in": 3600})

    def get(self, url, params=None, headers=None, timeout=None):
        self.gets.append((url, params, headers))
        for key, text in self.routes.items():
            if f"/{key}/" in url:
                return FakeResponse(text=text)
        return FakeResponse(status=404)


def _client(routes):
    return NetztransparenzClient("id", "secret", session=FakeSession(routes), pause_s=0)


def test_ntp_rebap_parses_german_decimals_and_both_sides():
    c = _client({"NrvSaldo/reBAP/Qualitaetsgesichert": REBAP_CSV})
    df = c.rebap(START, END)
    assert set(df["variant"]) == {"short", "long"}
    assert df.loc[df["variant"] == "short", "value"].tolist() == [103.97, 1104.06]
    assert df["ts_utc"].iloc[0] == START


def test_ntp_id_aep_keeps_gaps_as_missing_rows():
    c = _client({"IdAep": IDAEP_CSV})
    df = c.id_aep(START, END)
    assert len(df) == 2  # 00:15 is absent, i.e. index undefined
    assert df["value"].tolist() == [90.30, 58.48]


def test_ntp_system_balance_has_four_tso_variants_and_reuses_token():
    c = _client({"NrvSaldo/RZSaldo/Qualitaetsgesichert": RZ_CSV})
    df = c.system_balance(START, END)
    assert set(df["variant"]) == {"50Hertz", "Amprion", "TenneT", "TransnetBW"}
    assert c._session.posts == 1
    url, _params, headers = c._session.gets[0]
    assert url.endswith(
        "/NrvSaldo/RZSaldo/Qualitaetsgesichert/2024-06-10T00:00:00/2024-06-10T01:00:00"
    )
    assert headers["Authorization"] == "Bearer tok"


FORMAT1_CSV = (
    "Datum;von;Zeitzone von;bis;Zeitzone bis;50Hertz (MW);Amprion (MW);TenneT TSO (MW);TransnetBW (MW)\n"
    "2024-06-10;00:00;UTC;00:15;UTC;1.234,50;300,00;2.000,25;100,00\n"
    "2024-06-10;00:15;UTC;00:30;UTC;1.200,00;310,00;1.990,00;90,00\n"
)


def test_ntp_format1_forecast_and_actual_parse_per_tso():
    c = _client({"prognose/Wind": FORMAT1_CSV, "hochrechnung/Wind": FORMAT1_CSV})
    f = c.tso_forecast("Wind", START, END)
    a = c.tso_actual("Wind", START, END)
    assert set(f["variant"]) == {"50Hertz", "Amprion", "TenneT", "TransnetBW"}
    assert f.loc[f["variant"] == "50Hertz", "value"].tolist() == [1234.5, 1200.0]
    assert (f["kind"] == "archived_forecast").all() and (a["kind"] == "observed").all()
    assert f["series"].iloc[0] == "tso_forecast_wind" and a["series"].iloc[0] == "tso_actual_wind"
