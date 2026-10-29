"""GRIDEDGE desk dashboard.

Run:  uv run streamlit run src/gridedge/dashboard/app.py
Reads data/processed/dashboard.parquet (scripts/build_dashboard_data.py).
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from gridedge.config import ROOT
from gridedge.study.charts import GRID, INK, INK_2, MUTED, SERIES, _axis, layout

LOCAL = "Europe/Berlin"
POLICIES = {
    "always_cover": ("Always cover", SERIES[0]),
    "always_carry": ("Always carry", SERIES[0]),
    "calendar_carry": ("Carry on calendar", SERIES[2]),
    "nowcast_carry": ("Carry on nowcast", SERIES[3]),
    "oracle": ("Oracle (ceiling)", "#6b6a64"),
}

st.set_page_config(page_title="GRIDEDGE", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
    /* hide Streamlit chrome */
    [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"],
    .stDeployButton, #MainMenu, footer {display: none !important;}
    header[data-testid="stHeader"] {background: transparent;}
    .block-container {padding-top: 1.0rem; padding-bottom: 2rem; max-width: 1440px;}
    h1 {font-size: 1.6rem; font-weight: 600; letter-spacing: -0.01em; margin-bottom: 0.2rem;}
    h2, h3 {font-weight: 600; letter-spacing: -0.01em;}
    .ge-brand {font-size: 0.95rem; font-weight: 700; letter-spacing: 0.14em; color: #f0efec;}
    .ge-sub {font-size: 0.78rem; color: #898781; margin-top: 2px; margin-bottom: 14px;}
    div[data-testid="stMetric"] {background: #1a1a19; border: 1px solid rgba(255,255,255,0.08);
        border-radius: 4px; padding: 10px 14px;}
    div[data-testid="stMetricLabel"] p {color: #898781; font-size: 0.72rem; text-transform: uppercase;
        letter-spacing: 0.08em;}
    div[data-testid="stMetricValue"] {font-size: 1.45rem; font-variant-numeric: tabular-nums;}
    div[data-testid="stDataFrame"] {font-variant-numeric: tabular-nums;}
    .ge-note {color: #898781; font-size: 0.82rem;}
    .ge-pill {display:inline-block; padding: 2px 9px; border-radius: 3px; font-size: 0.76rem;
        font-weight: 600; letter-spacing: 0.02em; border: 1px solid rgba(255,255,255,0.10);}
    .ge-cover {background: rgba(57,135,229,0.14); color: #8fbcf0;}
    .ge-carry {background: rgba(201,133,0,0.18); color: #f0c060;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load() -> pd.DataFrame:
    df = pd.read_parquet(ROOT / "data" / "processed" / "dashboard.parquet")
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def kpi(label: str, value: str, help_text: str | None = None) -> None:
    st.metric(label, value, help=help_text)


def fmt_eur(x: float) -> str:
    return f"{x / 1e3:+,.0f} kEUR"


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------


def page_overview(df: pd.DataFrame) -> None:
    st.title("Overview")
    st.caption(
        "Cover the deviation intraday, or carry it to imbalance? A 150 MW wind + 50 MW solar desk in DE-LU, replayed quarter-hour by quarter-hour since January 2023."
    )

    d = df.dropna(subset=["spread", "deviation_mwh"])
    years = sorted(d["year"].unique())
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Quarter-hours replayed", f"{len(d):,}", "Jan 2023 to Sep 2026, 15-minute resolution")
    with c2:
        kpi(
            "Always carry, total",
            fmt_eur(d["gain_always_carry"].sum()),
            "Gain versus always covering, all years",
        )
    with c3:
        kpi(
            "Oracle ceiling, total",
            fmt_eur(d["gain_oracle"].sum()),
            "If the desk knew the system sign every period",
        )
    with c4:
        kpi(
            "Deviation volume / year",
            f"{d['deviation_mwh'].abs().sum() / len(years) / 1e3:,.1f} GWh",
            "Mean absolute deviation, summed",
        )

    st.subheader("Cumulative gain versus always covering")
    day = d.index.tz_convert(LOCAL).normalize()
    cum = pd.DataFrame(
        {
            k: d[f"gain_{k}"].groupby(day).sum().cumsum() / 1e3
            for k in POLICIES
            if k != "always_cover"
        }
    )
    fig = go.Figure()
    for k, (label, color) in POLICIES.items():
        if k == "always_cover":
            continue
        fig.add_trace(
            go.Scatter(
                x=cum.index,
                y=cum[k],
                name=label,
                mode="lines",
                line=dict(color=color, width=2, dash="dash" if k == "oracle" else "solid"),
                hovertemplate="%{y:+,.0f} kEUR<extra>" + label + "</extra>",
            )
        )
    fig.add_hline(y=0, line=dict(color=MUTED, width=1, dash="dot"))
    fig.update_xaxes(_axis())
    fig.update_yaxes(_axis(tickformat="+,.0f", title_text="kEUR"))
    fig.update_layout(
        layout(
            height=380,
            margin=dict(l=56, r=16, t=24, b=40),
            legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
        )
    )
    st.plotly_chart(fig, use_container_width=True, config=dict(displaylogo=False))

    st.subheader("By year")
    rows = []
    for y in years:
        g = d[d["year"] == y]
        absdev = g["deviation_mwh"].abs().sum()
        row = {
            "year": y,
            "deviation GWh": absdev / 1e3,
            "median |spread| EUR/MWh": g["spread"].abs().median(),
        }
        for k, (label, _) in POLICIES.items():
            if k == "always_cover":
                continue
            row[f"{label} kEUR"] = g[f"gain_{k}"].sum() / 1e3
        row["Always carry hit rate"] = (g["carry_gain_eur"] > 0).mean()
        rows.append(row)
    tbl = pd.DataFrame(rows).set_index("year")
    st.dataframe(
        tbl.style.format(
            {
                "deviation GWh": "{:,.1f}",
                "median |spread| EUR/MWh": "{:,.1f}",
                "Always carry hit rate": "{:.0%}",
                **{c: "{:+,.0f}" for c in tbl.columns if c.endswith("kEUR")},
            }
        ),
        use_container_width=True,
    )
    st.markdown(
        '<p class="ge-note">Gain = deviation × (reBAP − ID-AEP) + |deviation| × 1 EUR/MWh, relative to covering every period at the ID-AEP index. '
        "reBAP is an observed settlement price; ID-AEP is a near-delivery index used as a model estimate of the cover price, not an executable quote.</p>",
        unsafe_allow_html=True,
    )


def page_replay(df: pd.DataFrame) -> None:
    st.title("Historical replay")
    st.caption(
        "Pick a delivery day and step through it. Every number the desk sees at a quarter-hour was available before that quarter-hour, except the settlement outcome shown for scoring."
    )

    local_days = pd.Index(df.index.tz_convert(LOCAL).date).unique()
    dmin, dmax = local_days.min(), local_days.max()
    c1, c2, c3 = st.columns([1.2, 1, 2])
    with c1:
        default = dt.date(2024, 6, 3) if dt.date(2024, 6, 3) in set(local_days) else dmax
        day = st.date_input("Delivery day (local)", value=default, min_value=dmin, max_value=dmax)
    with c2:
        picks = {
            "3 Jun 2024, scarcity spike": dt.date(2024, 6, 3),
            "6 Apr 2026, negative scarcity": dt.date(2026, 4, 6),
            "28 Jun 2024, negative print": dt.date(2024, 6, 28),
            "3 Mar 2023, worst carry day": dt.date(2023, 3, 3),
        }
        pick = st.selectbox("Or jump to", ["(none)", *picks.keys()])
        if pick != "(none)":
            day = picks[pick]
    g = df[df.index.tz_convert(LOCAL).date == day].copy()
    if g.empty:
        st.warning("No data for that day.")
        return
    g["local"] = g.index.tz_convert(LOCAL)
    with c3:
        i = st.slider("Quarter-hour", 0, len(g) - 1, value=min(32, len(g) - 1), format="%d")
    row = g.iloc[i]
    t = row["local"]
    st.markdown(
        f"### {t:%A %d %B %Y}, delivery {t:%H:%M} to {(t + pd.Timedelta(minutes=15)):%H:%M} local"
    )

    # --- decision panel -----------------------------------------------------
    k1, k2, k3, k4, k5 = st.columns(5)
    dev = row["deviation_mwh"]
    with k1:
        kpi(
            "Position vs schedule",
            f"{dev:+.2f} MWh",
            "Portfolio actual minus day-ahead schedule for this quarter-hour. Positive = long.",
        )
    with k2:
        p = (
            row["p_short_nowcast"]
            if not np.isnan(row["p_short_nowcast"])
            else row["p_short_calendar"]
        )
        src = "nowcast" if not np.isnan(row["p_short_nowcast"]) else "calendar"
        kpi(
            f"P(short), {src}",
            f"{p:.0%}",
            "Ex-ante model probability that the system will be short",
        )
    with k3:
        kpi(
            "ID-AEP (cover)",
            f"{row['id_aep']:,.0f} €",
            "Near-delivery intraday index, model estimate of the cover price",
        )
    with k4:
        kpi(
            "reBAP (settled)",
            f"{row['rebap']:,.0f} €",
            "Observed after delivery",
        )
    with k5:
        kpi(
            "Carry − cover",
            f"{row['carry_gain_eur']:+,.0f} €",
            "deviation × (reBAP − ID-AEP) + cost credit",
        )

    pills = []
    for k, (label, _) in POLICIES.items():
        dec = row[f"dec_{k}"]
        cls = "ge-carry" if dec == "carry" else "ge-cover"
        pills.append(f'<span class="ge-pill {cls}">{label}: {dec}</span>')
    st.markdown(" ".join(pills), unsafe_allow_html=True)
    rev = row.get("rev_swrad_idx")
    revw = row.get("rev_wind3_idx")
    if rev is not None and not np.isnan(rev):
        st.markdown(
            f'<p class="ge-note">Weather revision since the day-ahead run: radiation {rev:+.0f} W/m², cubic wind {revw:+.0f}. System balance realised: {row["gcc"]:+,.0f} MW ({"short" if row["gcc"] > 0 else "long"}).</p>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<p class="ge-note">No weather nowcast before Feb 2024. System balance realised: {row["gcc"]:+,.0f} MW ({"short" if row["gcc"] > 0 else "long"}).</p>',
            unsafe_allow_html=True,
        )

    # --- day charts ---------------------------------------------------------
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.28, 0.22, 0.25, 0.25],
        subplot_titles=(
            "Desk: schedule vs actual (MW)",
            "System balance (MW, + = short)",
            "Prices (EUR/MWh)",
            "Cumulative gain vs always cover (EUR)",
        ),
    )
    x = g["local"]
    fig.add_trace(
        go.Scatter(
            x=x,
            y=g["pf_fc_mw"],
            name="Day-ahead schedule",
            line=dict(color=INK_2, width=2, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=g["pf_ac_mw"],
            name="Actual",
            line=dict(color=SERIES[0], width=2),
            fill="tonexty",
            fillcolor="rgba(57,135,229,0.12)",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=x,
            y=g["gcc"],
            name="System balance",
            marker=dict(color=np.where(g["gcc"] > 0, "#e66767", "#3987e5")),
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=x, y=g["id_aep"], name="ID-AEP (cover)", line=dict(color=SERIES[2], width=2)),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=g["rebap"], name="reBAP (imbalance)", line=dict(color=SERIES[1], width=2)
        ),
        row=3,
        col=1,
    )
    for k, (label, color) in POLICIES.items():
        if k in ("always_cover",):
            continue
        fig.add_trace(
            go.Scatter(x=x, y=g[f"gain_{k}"].cumsum(), name=label, line=dict(color=color, width=2)),
            row=4,
            col=1,
        )
    fig.add_vline(x=t, line=dict(color=INK, width=1, dash="dash"))
    for r in range(1, 5):
        fig.update_yaxes(_axis(), row=r, col=1)
        fig.update_xaxes(_axis(), row=r, col=1)
    fig.update_yaxes(_axis(tickformat="+,.0f"), row=2, col=1)
    fig.update_yaxes(_axis(tickformat="+,.0f"), row=4, col=1)
    fig.update_annotations(font=dict(color=INK, size=12))
    fig.update_layout(
        layout(
            height=880,
            margin=dict(l=56, r=16, t=36, b=90),
            legend=dict(orientation="h", y=-0.05, x=0, yanchor="top", bgcolor="rgba(0,0,0,0)"),
            hovermode="x unified",
        )
    )
    st.plotly_chart(fig, use_container_width=True, config=dict(displaylogo=False))

    with st.expander("Day summary"):
        rows = []
        for k, (label, _) in POLICIES.items():
            if k == "always_cover":
                continue
            carried = g[f"dec_{k}"] == "carry"
            rows.append(
                {
                    "policy": label,
                    "gain EUR": g[f"gain_{k}"].sum(),
                    "carried periods": int(carried.sum()),
                    "hit rate": (g.loc[carried, f"gain_{k}"] > 0).mean()
                    if carried.any()
                    else np.nan,
                }
            )
        st.dataframe(
            pd.DataFrame(rows)
            .set_index("policy")
            .style.format({"gain EUR": "{:+,.0f}", "hit rate": "{:.0%}"}),
            use_container_width=True,
        )


def page_market(df: pd.DataFrame) -> None:
    st.title("Market map")
    st.caption("Conditional frequencies from the settlement data. Filter by year.")
    d = df.dropna(subset=["gcc", "spread"])
    years = sorted(d["year"].unique())
    ysel = st.multiselect("Years", years, default=[y for y in years if y >= 2025])
    g = d[d["year"].isin(ysel)] if ysel else d
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("P(system short), local hour × month")
        hm = g.pivot_table(
            index="hour", columns="month", values="gcc", aggfunc=lambda s: (s > 0).mean()
        )
        fig = go.Figure(
            go.Heatmap(
                z=hm.values,
                x=[str(m) for m in hm.columns],
                y=[f"{h:02d}" for h in hm.index],
                zmin=0.3,
                zmax=0.7,
                zmid=0.5,
                colorscale=[[0, "#3987e5"], [0.5, "#383835"], [1, "#e66767"]],
                colorbar=dict(tickformat=".0%", thickness=12),
                hovertemplate="hour %{y}, month %{x}: %{z:.0%} short<extra></extra>",
            )
        )
        fig.update_yaxes(_axis(autorange="reversed", title_text="local hour"))
        fig.update_xaxes(_axis(title_text="month"))
        fig.update_layout(layout(height=520, margin=dict(l=56, r=16, t=16, b=48)))
        st.plotly_chart(fig, use_container_width=True, config=dict(displaylogo=False))
    with c2:
        st.subheader("Settlement spread by local hour (EUR/MWh)")
        q = g.groupby("hour")["spread"].quantile([0.1, 0.5, 0.9]).unstack()
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=q.index,
                y=q[0.9],
                name="90th pct",
                line=dict(color=GRID, width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=q.index,
                y=q[0.1],
                name="10th to 90th pct",
                line=dict(color=GRID, width=0),
                fill="tonexty",
                fillcolor="rgba(57,135,229,0.15)",
            )
        )
        fig.add_trace(
            go.Scatter(x=q.index, y=q[0.5], name="median", line=dict(color=SERIES[0], width=2))
        )
        fig.add_hline(y=0, line=dict(color=MUTED, width=1, dash="dot"))
        fig.update_xaxes(_axis(title_text="local hour"))
        fig.update_yaxes(_axis(tickformat="+.0f"))
        fig.update_layout(
            layout(
                height=520,
                margin=dict(l=56, r=16, t=16, b=48),
                legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
            )
        )
        st.plotly_chart(fig, use_container_width=True, config=dict(displaylogo=False))

    st.subheader("Does the day-ahead renewable miss predict the system sign?")
    bins = np.arange(-5000, 5001, 500)
    g2 = g.dropna(subset=["err_total"]).copy()
    g2["bin"] = pd.cut(g2["err_total"].clip(-4999, 4999), bins)
    agg = g2.groupby("bin", observed=True).agg(
        n=("gcc", "size"), p=("gcc", lambda s: (s > 0).mean()), sp=("spread", "mean")
    )
    agg = agg[agg["n"] >= 100]
    mids = [iv.mid for iv in agg.index]
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=("P(system short)", "Mean spread, reBAP − ID-AEP")
    )
    fig.add_trace(
        go.Scatter(
            x=mids,
            y=agg["p"],
            mode="lines+markers",
            line=dict(color=SERIES[0], width=2),
            marker=dict(size=7),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=mids,
            y=agg["sp"],
            mode="lines+markers",
            line=dict(color=SERIES[1], width=2),
            marker=dict(size=7),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_hline(y=0.5, line=dict(color=MUTED, width=1, dash="dot"), row=1, col=1)
    fig.add_hline(y=0, line=dict(color=MUTED, width=1, dash="dot"), row=1, col=2)
    fig.update_xaxes(_axis(title_text="renewable miss, actual − forecast (MW)", tickformat="+,d"))
    fig.update_yaxes(_axis(tickformat=".0%"), row=1, col=1)
    fig.update_yaxes(_axis(tickformat="+.0f"), row=1, col=2)
    fig.update_annotations(font=dict(color=INK, size=12))
    fig.update_layout(layout(height=380, margin=dict(l=56, r=16, t=40, b=48)))
    st.plotly_chart(fig, use_container_width=True, config=dict(displaylogo=False))


def page_research(df: pd.DataFrame) -> None:
    st.title("Research")
    st.markdown(
        """
**The question.** When wind and solar miss the day-ahead forecast, should a renewable desk cover the deviation in the intraday market, or carry it to imbalance settlement?

**The mechanism.** Germany's imbalance price (reBAP) is built from the intraday index plus a penalty in the direction that hurts whoever worsened the system imbalance. Carrying pays only when the system is on your side.

**Findings, in order.**
1. The desk's own miss and the system's penalty direction are driven by the same thing. A large miss is a reason to cover harder, not to carry. Carrying into misses above 2 GW loses 3 to 6 EUR/MWh.
2. The system sign is barely predictable the day before (AUC 0.56). Even perfect knowledge of the day's renewable miss only lifts it to 0.61.
3. A near-delivery weather nowcast (ICON runs at twelve points) sees the miss well, 60 to 68 percent sign accuracy on large misses, but the market absorbs it before delivery: zero correlation with the system balance.
4. The penalty for being wrong-sided halved in 2025. Not a rule change: balancing energy prices converged onto the intraday index, so the module-2 minimum distance now binds most of the time.
5. The prize for knowing the system sign is 19 to 43 EUR per MWh of deviation. It lives in periods driven by load error, outages and intraday behaviour, which a renewable forecast cannot see.

**The desk rule.** Cover. Cover hardest when the miss is large. Use the weather nowcast to size the cover, not to decide it.
        """
    )
    st.subheader("Reports")
    reports = {
        "Phase 1: forecast error vs system sign": "phase1_forecast_error.html",
        "Phase 2: baseline predictability": "phase2_baseline.html",
        "Phase 2: regime search": "phase2_regimes.html",
        "Phase 3: desk replay": "phase3_desk_replay.html",
        "Version 2: weather nowcast": "v2_nowcast.html",
    }
    choice = st.selectbox("Open a report", list(reports))
    path = ROOT / "reports" / reports[choice]
    if path.exists():
        st.components.v1.html(path.read_text(), height=940, scrolling=True)
    else:
        st.info("Report not generated yet. Run the matching script in scripts/.")


# ---------------------------------------------------------------------------


def main() -> None:
    df = load()
    with st.sidebar:
        st.markdown(
            '<div class="ge-brand">GRIDEDGE</div><div class="ge-sub">DE-LU &middot; 15-min &middot; 2023-01 to 2026-09</div>',
            unsafe_allow_html=True,
        )
        page = st.radio(
            "",
            ["Overview", "Historical replay", "Market map", "Research"],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown(
            '<p class="ge-note">Toy desk: 150 MW onshore wind, 50 MW solar, fixed share of the national fleet. Prices labelled by status: observed, archived forecast, model estimate, simulated.</p>',
            unsafe_allow_html=True,
        )
    {
        "Overview": page_overview,
        "Historical replay": page_replay,
        "Market map": page_market,
        "Research": page_research,
    }[page](df)


main()
