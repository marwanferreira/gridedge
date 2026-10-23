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
            y=1.14,
            x=0,
            yanchor="bottom",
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
