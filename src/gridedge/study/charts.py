"""Plotly figures for the study, with one shared dark desk theme.

Colour roles follow a validated palette: four categorical series slots in
fixed order (year 2023 to 2026), muted ink for text, hairline grid. Text never
takes a series colour.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SURFACE = "#1a1a19"
PAGE = "#0d0d0d"
INK = "#f0efec"
INK_2 = "#c3c2b7"
MUTED = "#898781"
GRID = "#2c2c2a"
AXIS = "#383835"
SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500"]  # slots 1-4, dark steps
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def layout(**kw) -> dict:
    base = dict(
        template="plotly_dark",
        paper_bgcolor=PAGE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=INK_2, size=13),
        title=dict(font=dict(color=INK, size=18), x=0.02, xanchor="left", y=0.98, yanchor="top"),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=INK_2),
            orientation="h",
            y=-0.10,
            x=0,
            yanchor="top",
        ),
        margin=dict(l=64, r=24, t=90, b=110),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=AXIS, font=dict(color=INK, family=FONT)),
    )
    base.update(kw)
    return base


def _axis(**kw) -> dict:
    base = dict(
        gridcolor=GRID,
        gridwidth=1,
        zeroline=False,
        linecolor=AXIS,
        tickfont=dict(color=MUTED, size=12),
        title_font=dict(color=INK_2, size=12),
    )
    base.update(kw)
    return base


def bin_by_error(
    df: pd.DataFrame, width_mw: int = 500, lim_mw: int = 5000, min_n: int = 150
) -> pd.DataFrame:
    """Per (year, error bin): P(system short), mean spread, count, and a
    normal-approximation standard error on the probability."""
    edges = np.arange(-lim_mw, lim_mw + width_mw, width_mw)
    d = df.dropna(subset=["err_total", "gcc", "spread"]).copy()
    d["bin"] = pd.cut(d["err_total"].clip(-lim_mw + 1, lim_mw - 1), edges)
    g = d.groupby(["year", "bin"], observed=True)
    out = pd.DataFrame(
        {
            "n": g.size(),
            "p_short": g["gcc"].apply(lambda s: (s > 0).mean()),
            "spread_mean": g["spread"].mean(),
            "spread_median": g["spread"].median(),
        }
    ).reset_index()
    out["mid"] = out["bin"].apply(lambda iv: (iv.left + iv.right) / 2).astype(float)
    out["se"] = np.sqrt(out["p_short"] * (1 - out["p_short"]) / out["n"])
    return out[out["n"] >= min_n]


def fig_forecast_error_vs_system(df: pd.DataFrame) -> go.Figure:
    """Phase 1 chart. Left: how often the system is short, as a function of
    the day-ahead renewable forecast error. Right: what that costs, as the
    mean reBAP minus ID-AEP spread. One line per year."""
    b = bin_by_error(df)
    years = sorted(b["year"].unique())
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            "Probability the system is short",
            "Mean settlement spread, reBAP minus ID-AEP (EUR/MWh)",
        ),
    )
    for i, y in enumerate(years):
        s = b[b["year"] == y]
        c = SERIES[i % len(SERIES)]
        fig.add_trace(
            go.Scatter(
                x=s["mid"],
                y=s["p_short"],
                name=str(y),
                legendgroup=str(y),
                mode="lines+markers",
                line=dict(color=c, width=2),
                marker=dict(size=8, color=c, line=dict(color=SURFACE, width=2)),
                customdata=np.stack([s["n"], s["se"]], axis=1),
                hovertemplate="%{y:.0%} short  (n=%{customdata[0]:,})<extra>" + str(y) + "</extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=s["mid"],
                y=s["spread_mean"],
                name=str(y),
                legendgroup=str(y),
                showlegend=False,
                mode="lines+markers",
                line=dict(color=c, width=2),
                marker=dict(size=8, color=c, line=dict(color=SURFACE, width=2)),
                hovertemplate="%{y:+.1f} EUR/MWh<extra>" + str(y) + "</extra>",
            ),
            row=2,
            col=1,
        )
    # reference lines: coin flip, zero spread
    fig.add_hline(y=0.5, line=dict(color=MUTED, width=1, dash="dot"), row=1, col=1)
    fig.add_hline(y=0.0, line=dict(color=MUTED, width=1, dash="dot"), row=2, col=1)
    fig.add_vline(x=0, line=dict(color=AXIS, width=1), row=1, col=1)
    fig.add_vline(x=0, line=dict(color=AXIS, width=1), row=2, col=1)

    fig.update_xaxes(_axis(tickformat="+,d"), row=1, col=1)
    fig.update_xaxes(_axis(tickformat="+,d"), row=1, col=2)
    fig.add_annotation(
        text="Day-ahead renewable forecast error, actual minus forecast (MW). Left of zero: wind and solar under-delivered.",
        xref="paper",
        yref="paper",
        x=0.5,
        y=-0.16,
        showarrow=False,
        font=dict(color=INK_2, size=12),
    )
    fig.update_yaxes(_axis(tickformat=".0%", range=[0.3, 0.7]), row=1, col=1)
    fig.update_yaxes(_axis(tickformat="+.0f"), row=2, col=1)
    fig.update_annotations(font=dict(color=INK, size=14))
    fig.update_layout(
        layout(
            title=dict(
                text="When wind and solar miss the day-ahead forecast, does the system end up short?"
                "<br><sup>DE-LU, 15-minute delivery periods, January 2023 to September 2026, one line per year.</sup>"
            ),
            height=820,
            autosize=True,
        )
    )
    return fig


def write_html(fig: go.Figure, path) -> None:
    fig.write_html(
        path,
        include_plotlyjs="cdn",
        full_html=True,
        config=dict(
            displaylogo=False, responsive=True, modeBarButtonsToRemove=["select2d", "lasso2d"]
        ),
    )


def fig_phase2(
    df: pd.DataFrame, preds: dict[str, pd.Series], results: dict[str, pd.DataFrame]
) -> go.Figure:
    """Phase 2 figure. Top left: calibration of the calendar model, by year.
    Top right: calibration of the error model. Bottom left: value per carried
    MWh at the 0.6 confidence band, by model and year. Bottom right: hour by
    month heatmap of P(system short), 2025-26, the trader's mental map."""
    from gridedge.study.baseline import calibration, hour_month_table

    fig = make_subplots(
        rows=2,
        cols=2,
        vertical_spacing=0.16,
        horizontal_spacing=0.10,
        subplot_titles=(
            "Calibration, calendar-only model (ex-ante)",
            "Calibration, model with realised forecast error (upper bound)",
            "Value of carrying when the model is >60% sure (EUR/MWh captured)",
            "P(system short) by local hour and month, 2025-26",
        ),
    )
    for col, name in ((1, "calendar"), (2, "error")):
        cal = calibration(df, preds[name])
        for i, y in enumerate(sorted(cal["year"].unique())):
            s = cal[(cal["year"] == y) & (cal["n"] >= 100)]
            fig.add_trace(
                go.Scatter(
                    x=s["p_mean"],
                    y=s["freq"],
                    name=str(y),
                    legendgroup=str(y),
                    showlegend=(col == 1),
                    mode="lines+markers",
                    line=dict(color=SERIES[i % 4], width=2),
                    marker=dict(size=8, color=SERIES[i % 4], line=dict(color=SURFACE, width=2)),
                    customdata=s["n"],
                    hovertemplate="predicted %{x:.0%}, realised %{y:.0%} (n=%{customdata:,})<extra>"
                    + str(y)
                    + "</extra>",
                ),
                row=1,
                col=col,
            )
        fig.add_trace(
            go.Scatter(
                x=[0.2, 0.8],
                y=[0.2, 0.8],
                mode="lines",
                line=dict(color=MUTED, width=1, dash="dot"),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=col,
        )
        fig.update_xaxes(
            _axis(title_text="predicted P(short)", tickformat=".0%", range=[0.2, 0.8]),
            row=1,
            col=col,
        )
        fig.update_yaxes(
            _axis(title_text="realised frequency", tickformat=".0%", range=[0.2, 0.8]),
            row=1,
            col=col,
        )

    years = list(results["calendar"].index)
    for j, name in enumerate(("calendar", "error")):
        r = results[name]
        fig.add_trace(
            go.Bar(
                x=[str(y) for y in years],
                y=r["value_eur_mwh_0.6"],
                name=name,
                marker=dict(color=SERIES[j], line=dict(color=SURFACE, width=2)),
                customdata=np.stack([r["call_share_0.6"], r["hit_rate_0.6"]], axis=1),
                hovertemplate="%{y:+.1f} EUR/MWh, calls on %{customdata[0]:.0%} of periods, hit rate %{customdata[1]:.0%}<extra>"
                + name
                + "</extra>",
                showlegend=True,
                legendgroup="models",
            ),
            row=2,
            col=1,
        )
    fig.update_yaxes(_axis(tickformat="+.0f"), row=2, col=1)
    fig.update_xaxes(_axis(), row=2, col=1)
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)

    hm = hour_month_table(df, (2025, 2026))
    fig.add_trace(
        go.Heatmap(
            z=hm.values,
            x=[str(m) for m in hm.columns],
            y=[f"{h:02d}" for h in hm.index],
            zmin=0.3,
            zmax=0.7,
            zmid=0.5,
            colorscale=[[0.0, "#3987e5"], [0.5, "#383835"], [1.0, "#e66767"]],
            colorbar=dict(
                title=dict(text="P(short)", font=dict(color=INK_2)),
                tickformat=".0%",
                tickfont=dict(color=MUTED),
                len=0.42,
                y=0.21,
                thickness=12,
            ),
            hovertemplate="hour %{y}, month %{x}: %{z:.0%} short<extra></extra>",
        ),
        row=2,
        col=2,
    )
    fig.update_xaxes(_axis(title_text="month"), row=2, col=2)
    fig.update_yaxes(_axis(title_text="local hour", autorange="reversed"), row=2, col=2)
    fig.update_annotations(font=dict(color=INK, size=13))
    fig.update_layout(
        layout(
            title=dict(
                text="How predictable is the sign of the German system imbalance the day before?"
                "<br><sup>Logit fitted on 2023-24, scored on 2025-26. Blue = system tends long, red = tends short.</sup>"
            ),
            height=900,
            legend=dict(
                bgcolor="rgba(0,0,0,0)",
                font=dict(color=INK_2),
                orientation="h",
                y=-0.06,
                x=0,
                yanchor="top",
            ),
        )
    )
    return fig


def fig_phase3(
    cum: pd.DataFrame, summ: pd.DataFrame, led: pd.DataFrame, policy_names: list[str]
) -> go.Figure:
    """Phase 3 figure. Top: cumulative gain versus always covering, kEUR, one
    line per policy. Bottom left: gain per MWh of deviation by year and
    policy. Bottom right: the ten worst quarter-hours of always-carry, the
    tail a desk is exposed to."""
    labels = {
        "always_cover": "Always cover",
        "always_carry": "Always carry",
        "model_carry": "Carry on calendar model",
        "oracle": "Oracle (ceiling)",
    }
    fig = make_subplots(
        rows=2,
        cols=2,
        vertical_spacing=0.16,
        horizontal_spacing=0.10,
        specs=[[{"colspan": 2}, None], [{}, {}]],
        subplot_titles=(
            "Cumulative gain versus always covering (kEUR)",
            "Gain per MWh of deviation, by year (EUR/MWh)",
            "Worst quarter-hours when always carrying (kEUR)",
        ),
    )
    for i, name in enumerate(policy_names):
        c = SERIES[i % 4]
        fig.add_trace(
            go.Scatter(
                x=cum.index,
                y=cum[name],
                name=labels.get(name, name),
                legendgroup=name,
                mode="lines",
                line=dict(color=c, width=2),
                hovertemplate="%{y:+,.0f} kEUR<extra>" + labels.get(name, name) + "</extra>",
            ),
            row=1,
            col=1,
        )
        s = summ.xs(name, level="policy")
        fig.add_trace(
            go.Bar(
                x=[str(y) for y in s.index],
                y=s["per_mwh_deviation"],
                name=labels.get(name, name),
                legendgroup=name,
                showlegend=False,
                marker=dict(color=c, line=dict(color=SURFACE, width=2)),
                customdata=np.stack([s["share_carried"], s["hit_rate"].fillna(0)], axis=1),
                hovertemplate="%{y:+.1f} EUR/MWh, carried %{customdata[0]:.0%}, hit rate %{customdata[1]:.0%}<extra>"
                + labels.get(name, name)
                + "</extra>",
            ),
            row=2,
            col=1,
        )
    fig.add_hline(y=0, line=dict(color=MUTED, width=1, dash="dot"), row=1, col=1)
    worst = led.nsmallest(10, "gain_always_carry")
    fig.add_trace(
        go.Bar(
            x=[t.tz_convert("Europe/Berlin").strftime("%d %b %Y %H:%M") for t in worst.index],
            y=worst["gain_always_carry"] / 1e3,
            showlegend=False,
            marker=dict(color="#e66767", line=dict(color=SURFACE, width=2)),
            customdata=np.stack([worst["deviation_mwh"], worst["rebap"]], axis=1),
            hovertemplate="%{y:,.1f} kEUR, deviation %{customdata[0]:+.1f} MWh, reBAP %{customdata[1]:,.0f}<extra></extra>",
        ),
        row=2,
        col=2,
    )
    fig.update_xaxes(_axis(), row=1, col=1)
    fig.update_yaxes(_axis(tickformat="+,.0f"), row=1, col=1)
    fig.update_xaxes(_axis(), row=2, col=1)
    fig.update_yaxes(_axis(tickformat="+.0f"), row=2, col=1)
    fig.update_xaxes(_axis(tickangle=-35, tickfont=dict(size=10, color=MUTED)), row=2, col=2)
    fig.update_yaxes(_axis(tickformat=",.0f"), row=2, col=2)
    fig.update_annotations(font=dict(color=INK, size=13))
    fig.update_layout(
        layout(
            title=dict(
                text="Cover the deviation intraday, or carry it to imbalance? 150 MW wind, 50 MW solar, DE-LU"
                "<br><sup>Gain relative to always covering at the ID-AEP index plus 1 EUR/MWh execution cost. No look-ahead in the model policy.</sup>"
            ),
            height=900,
            barmode="group",
            legend=dict(
                bgcolor="rgba(0,0,0,0)",
                font=dict(color=INK_2),
                orientation="h",
                y=-0.08,
                x=0,
                yanchor="top",
            ),
        )
    )
    return fig


def fig_regimes(summ: pd.DataFrame, sc: pd.DataFrame, policy_names: list[str]) -> go.Figure:
    """Regime figure. Top: gain per MWh of deviation by policy and year, with
    ex-ante policies in blue/aqua, bounds in orange/yellow, always-carry and
    oracle in muted tones. Bottom: share of the oracle prize that sits in
    scarcity periods, by year."""
    labels = {
        "always_carry": "Always carry",
        "cells_70": "Calendar cells >=70% (ex-ante)",
        "cells_65": "Calendar cells >=65% (ex-ante)",
        "big_error_2gw_carry": "Carry when |error| > 2 GW (diagnostic)",
        "big_error_4gw_carry": "Carry when |error| > 4 GW (diagnostic)",
        "oracle": "Oracle (ceiling)",
    }
    colors = {
        "always_carry": MUTED,
        "cells_70": SERIES[0],
        "cells_65": SERIES[2],
        "big_error_2gw_carry": SERIES[1],
        "big_error_4gw_carry": SERIES[3],
        "oracle": "#6b6a64",
    }
    fig = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.18,
        row_heights=[0.62, 0.38],
        subplot_titles=(
            "Gain per MWh of deviation versus always covering (EUR/MWh)",
            "Share of the oracle's prize in the top 1% of quarter-hours (tail concentration)",
        ),
    )
    for name in policy_names:
        s = summ.xs(name, level="policy")
        fig.add_trace(
            go.Bar(
                x=[str(y) for y in s.index],
                y=s["per_mwh_deviation"],
                name=labels.get(name, name),
                marker=dict(color=colors.get(name, MUTED), line=dict(color=SURFACE, width=2)),
                customdata=np.stack(
                    [s["share_carried"], s["hit_rate"].fillna(0), s["gain_vs_cover_keur"]], axis=1
                ),
                hovertemplate="%{y:+.1f} EUR/MWh, carried %{customdata[0]:.1%} of periods, hit %{customdata[1]:.0%}, total %{customdata[2]:+,.0f} kEUR<extra>"
                + labels.get(name, name)
                + "</extra>",
            ),
            row=1,
            col=1,
        )
    fig.add_hline(y=0, line=dict(color=MUTED, width=1, dash="dot"), row=1, col=1)
    fig.add_trace(
        go.Bar(
            x=[str(y) for y in sc.index],
            y=sc["top1pct_share_of_oracle"],
            showlegend=False,
            marker=dict(color="#e66767", line=dict(color=SURFACE, width=2)),
            customdata=np.stack(
                [sc["scarcity_periods"], sc["oracle_gain_in_scarcity_share"]], axis=1
            ),
            hovertemplate="%{y:.0%} of oracle gain in the top 1%% of periods; module 3 fired %{customdata[0]} times (%{customdata[1]:.0%} of gain)<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(_axis(tickformat="+.0f"), row=1, col=1)
    fig.update_yaxes(_axis(tickformat=".0%", range=[0, 1]), row=2, col=1)
    fig.update_xaxes(_axis(), row=1, col=1)
    fig.update_xaxes(_axis(), row=2, col=1)
    fig.update_annotations(font=dict(color=INK, size=13))
    fig.update_layout(
        layout(
            title=dict(
                text="Where is the carry edge? Regimes a desk can know, and the cost of carrying a large miss"
                "<br><sup>150 MW wind, 50 MW solar, DE-LU. Blue and aqua are ex-ante rules; orange and yellow carry into known large misses, which a desk should never do.</sup>"
            ),
            height=820,
            barmode="group",
            bargap=0.25,
            legend=dict(
                bgcolor="rgba(0,0,0,0)",
                font=dict(color=INK_2),
                orientation="h",
                y=-0.10,
                x=0,
                yanchor="top",
            ),
        )
    )
    return fig


def _binned(x: pd.Series, y: pd.Series, edges) -> pd.DataFrame:
    b = pd.cut(x, edges)
    g = pd.DataFrame({"x": x, "y": y, "b": b}).groupby("b", observed=True)
    out = pd.DataFrame(
        {
            "n": g.size(),
            "x": g["x"].mean(),
            "y": g["y"].mean(),
            "se": g["y"].std() / np.sqrt(g.size()),
        }
    )
    return out[out["n"] >= 100]


def fig_nowcast(
    d: pd.DataFrame, ev: pd.DataFrame, cum: pd.DataFrame, policy_names: list[str]
) -> go.Figure:
    """Nowcast figure. Top left: solar radiation revision vs solar miss.
    Top right: cubic wind revision vs wind miss. Bottom left: AUC calendar vs
    nowcast by year. Bottom right: cumulative desk gain by policy."""
    labels = {
        "calendar_carry": "Carry on calendar (60%)",
        "nowcast_carry": "Carry on nowcast (60%)",
        "nowcast_carry_70": "Carry on nowcast (70%)",
        "oracle": "Oracle (ceiling)",
    }
    fig = make_subplots(
        rows=2,
        cols=2,
        vertical_spacing=0.17,
        horizontal_spacing=0.10,
        subplot_titles=(
            "Solar: radiation revision (latest run minus day-ahead run) vs solar miss",
            "Wind: cubic wind-speed revision vs wind miss",
            "AUC for system sign, calendar vs nowcast (fit 2024)",
            "Desk gain versus always covering (kEUR, cumulative)",
        ),
    )
    years = sorted(d["year"].unique())
    for i, y in enumerate(years):
        g = d[d["year"] == y]
        c = SERIES[i % 4]
        s = _binned(g["rev_swrad_idx"], g["err_solar"], np.arange(-200, 201, 25))
        fig.add_trace(
            go.Scatter(
                x=s["x"],
                y=s["y"],
                name=str(y),
                legendgroup=str(y),
                mode="lines+markers",
                line=dict(color=c, width=2),
                marker=dict(size=7, color=c, line=dict(color=SURFACE, width=2)),
                customdata=s["n"],
                hovertemplate="rev %{x:+.0f} W/m2 -> miss %{y:+,.0f} MW (n=%{customdata:,})<extra>"
                + str(y)
                + "</extra>",
            ),
            row=1,
            col=1,
        )
        s = _binned(g["rev_wind3_idx"], g["err_wind"], np.arange(-600, 601, 75))
        fig.add_trace(
            go.Scatter(
                x=s["x"],
                y=s["y"],
                name=str(y),
                legendgroup=str(y),
                showlegend=False,
                mode="lines+markers",
                line=dict(color=c, width=2),
                marker=dict(size=7, color=c, line=dict(color=SURFACE, width=2)),
                customdata=s["n"],
                hovertemplate="rev %{x:+.0f} (m/s)^3 -> miss %{y:+,.0f} MW (n=%{customdata:,})<extra>"
                + str(y)
                + "</extra>",
            ),
            row=1,
            col=2,
        )
    for row_col in ((1, 1), (1, 2)):
        fig.add_hline(
            y=0, line=dict(color=MUTED, width=1, dash="dot"), row=row_col[0], col=row_col[1]
        )
        fig.add_vline(x=0, line=dict(color=AXIS, width=1), row=row_col[0], col=row_col[1])
    fig.update_xaxes(_axis(title_text="radiation revision (W/m2)", tickformat="+.0f"), row=1, col=1)
    fig.update_yaxes(_axis(title_text="solar miss (MW)", tickformat="+,.0f"), row=1, col=1)
    fig.update_xaxes(_axis(title_text="cubic wind revision", tickformat="+.0f"), row=1, col=2)
    fig.update_yaxes(_axis(title_text="wind miss (MW)", tickformat="+,.0f"), row=1, col=2)

    for j, model in enumerate(("calendar", "nowcast")):
        e = ev.xs(model, level="model")
        fig.add_trace(
            go.Bar(
                x=[str(y) for y in e.index],
                y=e["auc"],
                name=model,
                legendgroup="models",
                marker=dict(color=SERIES[j], line=dict(color=SURFACE, width=2)),
                customdata=np.stack(
                    [
                        e["call_share_0.6"],
                        e["hit_rate_0.6"].fillna(0),
                        e["value_eur_mwh_0.6"].fillna(0),
                    ],
                    axis=1,
                ),
                hovertemplate="AUC %{y:.3f}; calls %{customdata[0]:.0%}, hit %{customdata[1]:.0%}, %{customdata[2]:+.1f} EUR/MWh<extra>"
                + model
                + "</extra>",
            ),
            row=2,
            col=1,
        )
    fig.add_hline(y=0.5, line=dict(color=MUTED, width=1, dash="dot"), row=2, col=1)
    fig.update_yaxes(_axis(range=[0.45, 0.75], tickformat=".2f"), row=2, col=1)
    fig.update_xaxes(_axis(), row=2, col=1)

    for i, name in enumerate(policy_names):
        c = [SERIES[0], SERIES[2], SERIES[3], "#6b6a64"][i % 4]
        fig.add_trace(
            go.Scatter(
                x=cum.index,
                y=cum[name],
                name=labels.get(name, name),
                mode="lines",
                line=dict(color=c, width=2),
                hovertemplate="%{y:+,.0f} kEUR<extra>" + labels.get(name, name) + "</extra>",
            ),
            row=2,
            col=2,
        )
    fig.add_hline(y=0, line=dict(color=MUTED, width=1, dash="dot"), row=2, col=2)
    fig.update_yaxes(_axis(tickformat="+,.0f"), row=2, col=2)
    fig.update_xaxes(_axis(), row=2, col=2)
    fig.update_annotations(font=dict(color=INK, size=12))
    fig.update_layout(
        layout(
            title=dict(
                text="Does a near-delivery weather revision see the miss the day-ahead forecast could not?"
                "<br><sup>Open-Meteo ICON runs at 12 German points, capacity-weighted. Fit 2024, scored 2025-26. 150 MW wind, 50 MW solar.</sup>"
            ),
            height=900,
            barmode="group",
            legend=dict(
                bgcolor="rgba(0,0,0,0)",
                font=dict(color=INK_2),
                orientation="h",
                y=-0.08,
                x=0,
                yanchor="top",
            ),
        )
    )
    return fig
