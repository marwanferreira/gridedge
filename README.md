# GRIDEDGE

**Intraday rebalancing of a German renewable portfolio: cover the forecast revision, or carry it to imbalance?**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-v1%20complete%2C%20dashboard%20live-green.svg)](#roadmap)

---

## The trading problem

A renewable desk sells its expected wind and solar output in the day-ahead
auction. The day-ahead forecast is wrong, always. By the morning of delivery
the TSO forecast has moved, and for each 15-minute delivery period the desk is
now long or short against its schedule.

Every quarter-hour the desk has exactly two ways to close the gap:

| Action | Price paid or received | When it is known |
|---|---|---|
| Trade the deviation in the intraday market | Intraday price near delivery | Before gate closure |
| Do nothing and let it settle as imbalance | German imbalance price (reBAP) | After delivery |

The reBAP is not a neutral price. It is built from the intraday price index
plus a penalty in the direction that hurts whoever worsened the system
imbalance. Short when the system is short costs more than trading would have.
But long when the system is short gets paid the premium. The right call
therefore depends on predicting the sign of the system imbalance, which is
tightly linked to the aggregate renewable forecast error that every desk in
the zone is seeing at the same time.

This repository tests whether that link is exploitable, with real data, no
look-ahead, and realistic settlement.

## Research question

> In the DE-LU bidding zone, does the intraday revision of the TSO wind and
> solar forecast predict the spread between the imbalance price and the
> intraday price, and can a desk use it to decide when to cover and when to
> carry?

## Approach

1. **Data.** 15-minute series from January 2023: day-ahead and intraday
   renewable forecasts, actual generation and day-ahead prices from ENTSO-E;
   the reBAP imbalance price, the ID-AEP intraday index and the system balance
   from the German TSOs' Netztransparenz platform.
2. **Signal.** Forecast revision = intraday forecast (08:00 D) minus day-ahead
   forecast (18:00 D-1), per period, per technology.
3. **Study.** Revision versus reBAP-minus-ID-AEP spread, conditioned on hour,
   season, sign and size. In-sample 2023 to 2024, out-of-sample 2025 onward.
4. **Desk replay.** A wind and solar portfolio committed day-ahead, replayed
   chronologically with publication timestamps respected. Two policies:
   always cover, versus a rule learned in-sample. P&L and imbalance cost
   compared.

## Findings so far

1. **A renewable desk is wrong-sided on its own miss.** When the national
   fleet under-delivers, the desk is short and the system tends short, so
   the imbalance price sits above the intraday price. A large miss is a
   reason to cover harder, not to carry: carrying into misses above 2 GW
   loses 3 to 6 EUR/MWh.
2. **The system sign is barely predictable the day before.** AUC 0.56 from
   calendar and forecast level; 0.61 even with perfect knowledge of the
   day's renewable miss.
3. **A near-delivery weather nowcast sees the miss but not the sign.** ICON
   run revisions at twelve capacity-weighted points call the sign of large
   misses right 60 to 68 percent of the time, yet have zero correlation
   with the system balance. The intraday market absorbs the news first.
4. **The penalty for being wrong-sided halved in 2025.** Not a rule change:
   balancing energy prices converged onto the intraday index, so the
   module-2 minimum distance now binds most of the time.
5. **Knowing the system sign is worth 19 to 43 EUR per MWh of deviation.**
   That prize lives in periods driven by load error, outages and intraday
   behaviour, not by wind and solar.

The desk rule that follows: cover, cover hardest when the miss is large,
and use the nowcast to size the cover rather than to decide it.

## Dashboard

```bash
uv run python scripts/build_dashboard_data.py
uv run streamlit run src/gridedge/dashboard/app.py
```

Four pages: an overview with cumulative gain by policy, a historical replay
where you pick a delivery day and step through its 96 quarter-hours with the
desk's position, the model's probability, both prices and every policy's
decision, a market map, and the research reports embedded.

## What this is not

- Not a price forecasting model. Forecasting serves the decision, not the
  other way round.
- Not a claim of executable intraday returns. Free data has no order book.
  The ID-AEP index is a near-delivery reference, labelled as a model estimate
  wherever it is used as a cover price.
- Not a pan-European model. One zone, done properly, first.

## Market facts the model respects

- 15-minute imbalance settlement period, single symmetric reBAP for short and
  long balancing groups.
- Imbalance methodology harmonised June 2022; sample starts January 2023.
- Day-ahead auction hourly until 30 September 2025, 15-minute from
  1 October 2025. Every row carries the regime flag.
- Intraday continuous trading until 5 minutes before delivery within a
  control area, 30 minutes Germany-wide.

## Repository layout

```
src/gridedge/
  config.py        settings, paths, sample window
  data/            ENTSO-E, Netztransparenz, SMARD and Open-Meteo clients, DuckDB store
  features/        forecast errors, spreads, weather revision indices
  study/           baseline, regimes, nowcast, charts
  desk/            portfolio, replay engine, policies
  dashboard/       Streamlit app
scripts/           data pulls, report builders, dashboard data build
reports/           generated interactive reports
notebooks/         exploration only, nothing load-bearing
tests/             unit tests with mocked API responses
data/              raw and processed data, gitignored
```

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # add your ENTSO-E and Netztransparenz credentials
uv run pytest
```

Data access is free. Netztransparenz needs OAuth2 client credentials;
SMARD and Open-Meteo need nothing; ENTSO-E needs a security token.

## Roadmap

- [x] Market rules and data availability verified
- [x] Phase 1: data pipeline, first chart
- [x] Phase 2: empirical study and regime search
- [x] Phase 3: desk replay and policy comparison
- [x] Phase 4: decision-support dashboard with historical replay
- [x] Weather nowcast layer (Open-Meteo previous runs)
- [ ] System-level features: load forecast error, outages, auction prices
- [ ] ENTSO-E 08:00 intraday forecast (completeness)
- [ ] Battery as a third option; modelled execution; France

## Author

Marwan Ferreira da Silva

Financial engineering, CY Tech and Université Paris-Dauphine PSL. Formerly
Office of the Treasurer, Asian Infrastructure Investment Bank.

## License

MIT. See [LICENSE](LICENSE).
