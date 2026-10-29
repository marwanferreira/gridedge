"""Capture dashboard screenshots for the README with headless Chromium.

Usage (dashboard must be running on port 8501):
    uv run python scripts/screenshots.py
Writes assets/overview.png, assets/replay.png, assets/market_map.png.
"""

from __future__ import annotations

import time

from playwright.sync_api import sync_playwright

from gridedge.config import ROOT

URL = "http://localhost:8501"
OUT = ROOT / "assets"
PAGES = {
    "overview": ("Overview", 1180),
    "replay": ("Historical replay", 1750),
    "market_map": ("Market map", 1200),
}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1.5)
        page.goto(URL, wait_until="networkidle")
        page.wait_for_selector("text=GRIDEDGE", timeout=60_000)
        time.sleep(3)
        for name, (label, height) in PAGES.items():
            page.get_by_text(label, exact=True).first.click()
            page.wait_for_load_state("networkidle")
            time.sleep(4)
            page.screenshot(
                path=str(OUT / f"{name}.png"),
                clip={"x": 0, "y": 0, "width": 1600, "height": height},
                full_page=True,
            )
            print("wrote", OUT / f"{name}.png")
        browser.close()


if __name__ == "__main__":
    main()
