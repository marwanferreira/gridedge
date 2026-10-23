# GRIDEDGE

**Intraday rebalancing of a German renewable portfolio: cover the forecast revision, or carry it to imbalance?**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-phase%201%20data%20pipeline-orange.svg)](#roadmap)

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
  data/            ENTSO-E and Netztransparenz clients, DuckDB store
  features/        forecast revisions, spreads, regime flags
  study/           empirical analysis
  desk/            portfolio, replay engine, policies, P&L
scripts/           command-line entry points for data pulls and reports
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

Data access is free with registration:

- ENTSO-E Transparency Platform RESTful API security token.
- Netztransparenz WebAPI client credentials (OAuth2).

## Roadmap

- [x] Market rules and data availability verified
- [ ] **Phase 1:** data pipeline, first chart
- [ ] Phase 2: empirical study
- [ ] Phase 3: desk replay and policy comparison
- [ ] Phase 4: decision-support dashboard with historical replay
- [ ] Later: own weather-based forecasts, battery, execution model, timing

## Author

Marwan Ferreira da Silva

Financial engineering, CY Tech and Université Paris-Dauphine PSL. Formerly
Office of the Treasurer, Asian Infrastructure Investment Bank.

## License

MIT. See [LICENSE](LICENSE).
