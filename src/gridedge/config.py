"""Project settings, paths and fixed market constants.

Everything that is a decision rather than a computation lives here, so that
the rest of the code never hard-codes a date, a path or a zone.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

# Repository root is three levels up from this file: src/gridedge/config.py
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"
DB_PATH = PROCESSED_DIR / "gridedge.duckdb"

# Bidding zone and control areas (ENTSO-E EIC codes via entsoe-py names)
BIDDING_ZONE = "DE_LU"
CONTROL_AREAS = ("DE_50HZ", "DE_AMPRION", "DE_TENNET", "DE_TRANSNET")

# Sample window (decisions log, 2026-10-23). All timestamps UTC.
SAMPLE_START = pd.Timestamp("2023-01-01 00:00", tz="UTC")
SAMPLE_END = pd.Timestamp("2026-10-01 00:00", tz="UTC")  # exclusive
IN_SAMPLE_END = pd.Timestamp("2025-01-01 00:00", tz="UTC")  # exclusive

# Day-ahead auction moved from hourly to 15-minute MTU for delivery day
# 1 October 2025 (local time). Rows before this carry da_resolution="PT60M".
DA_15MIN_START = pd.Timestamp("2025-10-01 00:00", tz="Europe/Berlin").tz_convert("UTC")

LOCAL_TZ = "Europe/Berlin"
RESOLUTION = "15min"


@dataclass(frozen=True)
class Settings:
    """Credentials and runtime options, read from the environment or .env."""

    entsoe_api_key: str = ""
    ntp_client_id: str = ""
    ntp_client_secret: str = ""
    db_path: Path = field(default=DB_PATH)

    @classmethod
    def from_env(cls, dotenv_path: Path | None = None) -> Settings:
        load_dotenv(dotenv_path or ROOT / ".env", override=False)
        return cls(
            entsoe_api_key=os.getenv("ENTSOE_API_KEY", ""),
            ntp_client_id=os.getenv("NETZTRANSPARENZ_CLIENT_ID", ""),
            ntp_client_secret=os.getenv("NETZTRANSPARENZ_CLIENT_SECRET", ""),
            db_path=Path(os.getenv("GRIDEDGE_DB_PATH", str(DB_PATH))),
        )

    def require_entsoe(self) -> None:
        if not self.entsoe_api_key:
            raise RuntimeError("ENTSOE_API_KEY is not set. Copy .env.example to .env.")

    def require_ntp(self) -> None:
        if not (self.ntp_client_id and self.ntp_client_secret):
            raise RuntimeError(
                "NETZTRANSPARENZ_CLIENT_ID / NETZTRANSPARENZ_CLIENT_SECRET are not set."
            )


def month_chunks(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Split [start, end) into calendar-month chunks for API calls.

    ENTSO-E caps most requests at one year; months keep responses small and
    make partial re-pulls cheap.
    """
    edges = pd.date_range(start.floor("D"), end, freq="MS", tz=start.tz)
    edges = [e for e in edges if start < e < end]
    points = [start, *edges, end]
    return [(points[i], points[i + 1]) for i in range(len(points) - 1)]
