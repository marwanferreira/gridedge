"""Pull raw series into the DuckDB store.

Usage:
    uv run python scripts/pull_data.py --start 2024-01-01 --end 2024-02-01
    uv run python scripts/pull_data.py --full            # whole sample window
    uv run python scripts/pull_data.py --only entsoe     # or netztransparenz, smard, openmeteo
    uv run python scripts/pull_data.py --coverage        # just print what is stored
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from gridedge.config import SAMPLE_END, SAMPLE_START, Settings
from gridedge.data.entsoe_client import EntsoeClient
from gridedge.data.netztransparenz_client import NetztransparenzClient
from gridedge.data.openmeteo_client import OpenMeteoClient
from gridedge.data.openmeteo_locations import POINTS
from gridedge.data.smard_client import FILTERS, SmardClient
from gridedge.data.store import Store

log = logging.getLogger("pull_data")


def pull_entsoe(store: Store, settings: Settings, start: pd.Timestamp, end: pd.Timestamp) -> None:
    settings.require_entsoe()
    c = EntsoeClient(settings.entsoe_api_key)
    for name in (
        "res_forecast_da",
        "res_forecast_id",
        "generation_actual",
        "da_price",
        "imbalance_price",
    ):
        log.info("ENTSO-E %s %s -> %s", name, start.date(), end.date())
        n = store.upsert(getattr(c, name)(start, end))
        log.info("  %d rows", n)


def pull_ntp(store: Store, settings: Settings, start: pd.Timestamp, end: pd.Timestamp) -> None:
    settings.require_ntp()
    c = NetztransparenzClient(settings.ntp_client_id, settings.ntp_client_secret)
    for name in ("rebap", "id_aep", "system_balance", "aep_modules"):
        log.info("Netztransparenz %s %s -> %s", name, start.date(), end.date())
        n = store.upsert(getattr(c, name)(start, end))
        log.info("  %d rows", n)


def pull_smard(store: Store, start: pd.Timestamp, end: pd.Timestamp) -> None:
    c = SmardClient()
    for series, variant in FILTERS:
        log.info("SMARD %s %s %s -> %s", series, variant, start.date(), end.date())
        n = store.upsert(c.pull(series, variant, start, end))
        log.info("  %d rows", n)


def pull_openmeteo(store: Store, start: pd.Timestamp, end: pd.Timestamp) -> None:
    c = OpenMeteoClient()
    for p in POINTS:
        log.info("Open-Meteo %s %s -> %s", p.name, start.date(), end.date())
        n = store.upsert(c.pull_point(p, start, end))
        log.info("  %d rows", n)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=str, help="UTC date, inclusive")
    p.add_argument("--end", type=str, help="UTC date, exclusive")
    p.add_argument("--full", action="store_true", help="whole sample window")
    p.add_argument("--only", choices=["entsoe", "netztransparenz", "smard", "openmeteo"])
    p.add_argument("--coverage", action="store_true")
    a = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings.from_env()

    with Store(settings.db_path) as store:
        if a.coverage:
            pd.set_option("display.width", 200)
            print(store.coverage().to_string(index=False))
            return
        if a.full:
            start, end = SAMPLE_START, SAMPLE_END
        elif a.start and a.end:
            start, end = pd.Timestamp(a.start, tz="UTC"), pd.Timestamp(a.end, tz="UTC")
        else:
            p.error("give --start and --end, or --full")
        if a.only in (None, "entsoe"):
            pull_entsoe(store, settings, start, end)
        if a.only in (None, "netztransparenz"):
            pull_ntp(store, settings, start, end)
        if a.only in (None, "smard"):
            pull_smard(store, start, end)
        if a.only in (None, "openmeteo"):
            pull_openmeteo(store, start, end)
        print(store.coverage().to_string(index=False))


if __name__ == "__main__":
    main()
