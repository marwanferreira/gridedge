# GRIDEDGE

**Intraday rebalancing of a German renewable portfolio: cover the forecast revision, or carry it to imbalance?**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-v1%20complete%2C%20dashboard%20live-green.svg)](#roadmap)

---

![Historical replay: 3 June 2024, the system goes 2 GW short at 08:45 and the imbalance price prints 14,129 EUR/MWh](assets/replay.png)

*Historical replay. Pick a delivery day, step through its 96 quarter-hours, and see the desk's position, the ex-ante probability, both prices and every policy's call. Here: 3 June 2024, the morning the system went 2 GW short.*

<table>
<tr>
<td width="50%"><img src="assets/overview.png" alt="Overview: cumulative gain versus always covering, four policies, 2023 to 2026"></td>
<td width="50%"><img src="assets/market_map.png" alt="Market map: probability the system is short by local hour and month, and the settlement spread by hour"></td>
</tr>
<tr>
<td><em>Overview. Always carrying loses every year but one; the oracle shows what knowing the system sign would be worth.</em></td>
<td><em>Market map. Spring and summer middays the system is long; winter afternoons and evenings it is short.</em></td>
</tr>
</table>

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

> In the DE-LU bidding zone, can a renewable desk predict the sign of the
> system imbalance well enough, from information available before delivery,
> to know when carrying a deviation to imbalance beats covering it intraday?

## What was actually built

1. **Data.** 15-minute series, January 2023 to September 2026, 131,424
   quarter-hours. German wind and solar day-ahead forecasts and actuals from
   SMARD (Bundesnetzagentur). The reBAP imbalance price, the ID-AEP intraday
   index, the four control-area balances and the three AEP modules from the
   German TSOs' Netztransparenz WebAPI. Archived weather forecasts at two lead
   times from Open-Meteo's Previous Runs API, January 2024 onward. Every row
   in the store carries a label: observed, archived forecast, model estimate
   or simulated. An ENTSO-E client exists and is unit-tested but has not been
   run; API access is still pending.
2. **Signals tested.** The day-ahead renewable forecast error (actual minus
   day-ahead forecast); calendar features; and the weather revision between
   the day-ahead model run and the latest run before delivery, aggregated at
   twelve capacity-weighted points.
3. **Study.** Logistic regression for "system short", fitted on 2023-24 and
   scored on 2025-26 (weather models fitted on 2024). Calibration, AUC, value
   per carried MWh, hour-by-month structure, and a regime search.
4. **Desk replay.** A 150 MW wind, 50 MW solar portfolio modelled as a fixed
   share of the national fleet, replayed every quarter-hour. Four policies:
   always cover, always carry, carry when the ex-ante model is confident, and
   an oracle that knows the outcome. Gain is measured relative to covering,
   using the identity gain = deviation x (reBAP - ID-AEP) + |deviation| x cost.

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

## Simplifications a reader should know

- The portfolio's deviation is a fixed share of the national miss, so it has
  no idiosyncratic error. A real asset's own error is only partly correlated
  with the national one, and that is where carrying could pay. The "cover"
  conclusion is conditional on this assumption.
- The cover price is the ID-AEP index plus 1 EUR/MWh. The index is a
  near-delivery volume-weighted average, not an executable quote; real
  execution in the last half hour costs more.
- The desk is assumed to know its deviation exactly when it decides.
- Policy gains of a few kEUR a year carry no confidence intervals and
  should be read as noise. The oracle number is robust.
- Installed capacities used to scale the portfolio are approximate year-end
  figures, interpolated.

## What this is not

- Not a price forecasting model. Forecasting serves the decision.
- Not a claim of executable intraday returns. Free data has no order book.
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
scripts/           data pulls, report builders, dashboard data build, screenshots
assets/            README screenshots
reports/           generated interactive reports
notebooks/         exploration only, nothing load-bearing
tests/             unit tests with mocked API responses
data/              raw and processed data, gitignored
```

## Setup and reproduction

Requires [uv](https://docs.astral.sh/uv/). Netztransparenz needs free OAuth2
client credentials from its WebAPI portal; SMARD and Open-Meteo need nothing.
The ENTSO-E key is optional and unused by the current pipeline.

```bash
uv sync
cp .env.example .env            # fill NETZTRANSPARENZ_CLIENT_ID / _SECRET
uv run pytest                   # 26 tests, mocked APIs, no network
```

Data pulls, about 15 minutes in total:

```bash
uv run python scripts/pull_data.py --only netztransparenz --full
uv run python scripts/pull_data.py --only smard --full
uv run python scripts/pull_data.py --only openmeteo --full   # archive starts Jan 2024
```

Features, reports and dashboard, in order:

```bash
uv run python scripts/make_report_phase1.py      # builds data/processed/features.parquet on first run
uv run python scripts/make_report_phase2.py
uv run python scripts/make_report_regimes.py
uv run python scripts/make_report_phase3.py
uv run python scripts/make_report_nowcast.py
uv run python scripts/build_dashboard_data.py
uv run streamlit run src/gridedge/dashboard/app.py
```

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
