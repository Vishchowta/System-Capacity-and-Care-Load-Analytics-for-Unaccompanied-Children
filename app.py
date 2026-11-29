"""
UAC System Capacity & Care Load Analytics — Streamlit Dashboard
Place data.csv in the same folder, then:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go



st.set_page_config(
    page_title="UAC Capacity & Care Load Analytics",
    page_icon="🏥", layout="wide", initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #111827 45%, #1e1b4b 100%);
        color: #f8fafc;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .hero-card {
        background: linear-gradient(135deg, rgba(124, 58, 237, 0.95), rgba(236, 72, 153, 0.88));
        padding: 34px 38px;
        border-radius: 28px;
        box-shadow: 0 18px 45px rgba(0, 0, 0, 0.35);
        margin-bottom: 28px;
        border: 1px solid rgba(255,255,255,0.18);
    }
    .hero-title {
        font-size: 44px;
        font-weight: 900;
        color: white;
        margin-bottom: 8px;
        letter-spacing: -0.04em;
    }
    .hero-subtitle {
        font-size: 18px;
        color: #fdf2f8;
        max-width: 920px;
        line-height: 1.55;
    }
    .section-title {
        font-size: 25px;
        font-weight: 800;
        color: #f8fafc;
        margin-top: 10px;
        margin-bottom: 12px;
    }
    .kpi-card {
        background: rgba(15, 23, 42, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-radius: 22px;
        padding: 22px 18px;
        box-shadow: 0 14px 32px rgba(0,0,0,0.28);
        min-height: 138px;
    }
    .kpi-label {
        font-size: 13px;
        color: #cbd5e1;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 700;
        margin-bottom: 8px;
    }
    .kpi-value {
        font-size: 30px;
        color: #ffffff;
        font-weight: 900;
        margin-bottom: 4px;
    }
    .kpi-note {
        font-size: 12px;
        color: #94a3b8;
    }
    .insight-card {
        background: rgba(30, 41, 59, 0.86);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 20px;
        padding: 20px 22px;
        box-shadow: 0 12px 30px rgba(0,0,0,0.24);
        margin-bottom: 14px;
    }
    .insight-card h4 { color: #ffffff; margin-bottom: 8px; }
    .insight-card p, .insight-card li { color: #dbeafe; font-size: 15px; line-height: 1.55; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #020617 0%, #111827 100%);
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    section[data-testid="stSidebar"] * { color: #f8fafc !important; }

    div[data-testid="stMetric"] {
        background: rgba(15,23,42,0.82);
        border-radius: 18px;
        padding: 16px;
        border: 1px solid rgba(148,163,184,0.18);
    }
    button[data-baseweb="tab"] {
        font-weight: 700;
        border-radius: 14px 14px 0 0;
    }
    .stDataFrame { border-radius: 18px; overflow: hidden; }
    .stButton > button, .stDownloadButton > button {
        border-radius: 14px;
        border: 0;
        font-weight: 800;
        background: linear-gradient(135deg, #7c3aed, #ec4899);
        color: white;
        padding: 0.7rem 1.1rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ============================================================
# CONFIG
# ============================================================
ALIASES = {
    "date": "date",
    "children apprehended and placed in cbp custody": "cbp_intake",
    "children in cbp custody": "cbp_custody",
    "children transferred out of cbp custody": "cbp_transfers",
    "children in hhs care": "hhs_care",
    "children discharged from hhs care": "hhs_discharges",
}
NUMERIC = ["cbp_intake", "cbp_custody", "cbp_transfers", "hhs_care", "hhs_discharges"]

LABELS = {
    "cbp_intake": "CBP Intake (Apprehensions)",
    "cbp_custody": "Children in CBP Custody",
    "cbp_transfers": "Transfers to HHS",
    "hhs_care": "Children in HHS Care",
    "hhs_discharges": "HHS Discharges (Reunifications)",
    "total_load": "Total System Load (CBP + HHS)",
    "net_intake": "Net Daily Intake",
    "backlog": "Cumulative Backlog",
}

SUM_COLS  = ["cbp_intake", "cbp_transfers", "hhs_discharges", "net_intake"]
LAST_COLS = ["cbp_custody", "hhs_care", "total_load", "backlog"]
MEAN_COLS = ["roll7_load", "roll14_load", "roll7_net", "roll14_net",
             "roll14_std", "load_growth_pct"]
MAX_COLS  = ["reported", "high_load", "strain", "relief"]

C_CBP, C_HHS, C_TOT = "#1f77b4", "#d62728", "#2ca02c"
C_NET_POS, C_NET_NEG = "#d62728", "#2ca02c"

def _canon(c):
    return str(c).lower().replace("*", "").replace("  ", " ").strip()

# ============================================================
# DATA PIPELINE
# ============================================================
@st.cache_data(show_spinner=False)
def load_raw(source):
    df = pd.read_csv(source)
    rename = {c: ALIASES[_canon(c)] for c in df.columns if _canon(c) in ALIASES}
    df = df.rename(columns=rename)
    miss = [v for v in ALIASES.values() if v not in df.columns]
    if miss:
        raise ValueError(f"Missing required columns: {miss}")

    df = df[["date"] + NUMERIC].copy()
    df = df.dropna(how="all")
    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(),
                                format="%B %d, %Y", errors="coerce")
    df = df.dropna(subset=["date"])
    for c in NUMERIC:
        s = df[c].astype(str).str.replace(",", "", regex=False).str.strip()
        df[c] = pd.to_numeric(s, errors="coerce")
    df = df.dropna(subset=NUMERIC, how="all")
    df = df.sort_values("date").reset_index(drop=True)
    return df

@st.cache_data(show_spinner=False)
def build_daily(df):
    full = pd.date_range(df.date.min(), df.date.max(), freq="D")
    d = df.drop_duplicates("date").set_index("date").sort_index()
    d = d.reindex(full)
    d["reported"] = d["hhs_care"].notna()
    d[NUMERIC] = d[NUMERIC].interpolate(method="time", limit_direction="both")
    return d.rename_axis("date")

@st.cache_data(show_spinner=False)
def enrich(d):
    d = d.copy()
    d["total_load"]      = d["cbp_custody"] + d["hhs_care"]
    d["net_intake"]      = d["cbp_transfers"] - d["hhs_discharges"]
    d["load_growth_pct"] = d["total_load"].pct_change() * 100
    d["backlog"]         = d["net_intake"].cumsum()

    d["roll7_load"]  = d["total_load"].rolling(7,  min_periods=1).mean()
    d["roll14_load"] = d["total_load"].rolling(14, min_periods=1).mean()
    d["roll7_net"]   = d["net_intake"].rolling(7,  min_periods=1).mean()
    d["roll14_net"]  = d["net_intake"].rolling(14, min_periods=1).mean()
    d["roll14_std"]  = d["total_load"].rolling(14, min_periods=2).std()

    p90 = d["total_load"].quantile(0.90)
    d["high_load"] = d["total_load"] >= p90
    d["strain"] = (d["roll7_net"] > 0) & (d["total_load"] > d["roll14_load"])
    d["relief"] = (d["roll7_net"] < 0) & (d["total_load"] < d["roll14_load"])
    return d

@st.cache_data(show_spinner=False)
def quality_report(df, d):
    full = pd.date_range(df.date.min(), df.date.max(), freq="D")
    cbp_res = d["cbp_custody"] - (d["cbp_custody"].shift(1) + d["cbp_intake"] - d["cbp_transfers"])
    hhs_res = d["hhs_care"]   - (d["hhs_care"].shift(1)   + d["cbp_transfers"] - d["hhs_discharges"])
    return {
        "Rows (non-empty)": len(df),
        "Reporting days": df["date"].nunique(),
        "Calendar days in span": len(full),
        "Missing calendar days": len(full) - df["date"].nunique(),
        "Coverage %": round(100 * df["date"].nunique() / len(full), 1),
        "Duplicate dates": int(df["date"].duplicated().sum()),
        "Null cells": int(df[NUMERIC].isna().sum().sum()),
        "CBP stock-flow MAE (children/day)": round(float(cbp_res.abs().mean()), 1),
        "HHS stock-flow MAE (children/day)": round(float(hhs_res.abs().mean()), 1),
        "Days transfers > CBP custody": int((df["cbp_transfers"] > df["cbp_custody"]).sum()),
        "Days discharges > HHS care": int((df["hhs_discharges"] > df["hhs_care"]).sum()),
    }, cbp_res, hhs_res

def resample(d, freq):
    if freq == "Daily":
        return d
    rule = {"Weekly": "W-MON", "Monthly": "MS"}[freq]
    agg = {}
    for c in d.columns:
        agg[c] = ("sum" if c in SUM_COLS else "last" if c in LAST_COLS
                  else "mean" if c in MEAN_COLS else "max")
    return d.resample(rule).agg(agg)

# ============================================================
# KPI ENGINE
# ============================================================
def kpis(d):
    if d.empty:
        return {}
    t, dis = d["cbp_transfers"].sum(), d["hhs_discharges"].sum()
    net = t - dis
    load = d["total_load"]
    vol = load.pct_change().std() * 100
    return {
        "Total Children Under Care": float(load.iloc[-1]),
        "Peak System Load": float(load.max()),
        "Avg System Load": float(load.mean()),
        "Net Intake Pressure": int(net),
        "Avg Daily Net Intake": round(float(net / len(d)), 2),
        "Backlog Accumulation Rate (/day)": round(float(net / len(d)), 2),
        "Discharge Offset Ratio": round(float(dis / t), 3) if t else np.nan,
        "Care Load Volatility Index (%)": round(float(vol), 2),
        "Days in Strain": int(d["strain"].sum()),
        "Days in Relief": int(d["relief"].sum()),
    }

def fmt(v):
    if isinstance(v, float):
        return f"{v:,.1f}" if abs(v) < 1000 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)

# ============================================================
# LOAD DATA
# ============================================================

from pathlib import Path

st.sidebar.title("🏥 UAC Analytics")
st.sidebar.markdown("**System Capacity & Care Load**")

# Upload option
up = st.sidebar.file_uploader(
    "Upload cleaned UAC CSV",
    type=["csv"]
)

# Your screenshot shows that the file is named data.csv
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_FILE = BASE_DIR / "data.csv"

# Load uploaded file or default CSV
source = up if up is not None else DEFAULT_FILE

try:
    if up is None and not DEFAULT_FILE.exists():
        st.error(f"Data file not found: {DEFAULT_FILE}")
        st.stop()

    raw = load_raw(source)

    if raw.empty:
        st.error("The CSV file contains no valid records.")
        st.stop()

    st.sidebar.success(
        f"Successfully loaded {len(raw):,} records"
    )

except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# Create daily dataset
daily = enrich(build_daily(raw))

# Data quality report
QR, cbp_res, hhs_res = quality_report(raw, daily)

# ============================================================
# SIDEBAR CONTROLS
# ============================================================
st.sidebar.header("Filters")
dmin, dmax = daily.index.min().date(), daily.index.max().date()
start, end = st.sidebar.date_input(
    "Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax,
)
start, end = pd.Timestamp(start), pd.Timestamp(end)
gran = st.sidebar.radio("Time granularity", ["Daily", "Weekly", "Monthly"], index=0)

view = resample(daily.loc[start:end], gran)
if view.empty:
    st.warning("No data in the selected range.")
    st.stop()

show_metrics = st.sidebar.multiselect(
    "Metrics on overview chart",
    ["total_load", "cbp_custody", "hhs_care", "cbp_transfers", "hhs_discharges"],
    default=["total_load", "cbp_custody", "hhs_care"],
)

# ============================================================
# HEADER
# ============================================================
st.title("System Capacity & Care Load Analytics")
st.caption("Unaccompanied Children (UAC) Care Pipeline · CBP → HHS → Sponsor Reunification")

tab_ov, tab_cmp, tab_net, tab_strain, tab_fc, tab_dq = st.tabs(
    ["📊 System Overview", "⚖️ CBP vs HHS", "🔁 Net Intake & Backlog",
     "🚨 Strain & Volatility", "🔮 Forecast", "🧪 Data Quality"]
)

# ---------- TAB 1: OVERVIEW ----------
with tab_ov:
    K = kpis(view)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Children Under Care", fmt(K["Total Children Under Care"]),
              f"{view['total_load'].iloc[-1] - view['total_load'].iloc[0]:+,.0f} vs window start")
    c2.metric("Peak System Load", fmt(K["Peak System Load"]))
    c3.metric("Net Intake Pressure", fmt(K["Net Intake Pressure"]),
              "deficit" if K["Net Intake Pressure"] < 0 else "accumulating")
    c4.metric("Discharge Offset Ratio", f"{K['Discharge Offset Ratio']:.2f}",
              "outflow covers inflow" if K["Discharge Offset Ratio"] >= 1 else "inflow exceeds outflow")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Backlog Accum. Rate /day", f"{K['Backlog Accumulation Rate (/day)']:+.2f}")
    c6.metric("Care Load Volatility", f"{K['Care Load Volatility Index (%)']:.2f}%")
    c7.metric("Days in Strain", fmt(K["Days in Strain"]))
    c8.metric("Days in Relief", fmt(K["Days in Relief"]))

    st.markdown("### Total System Load & Rolling Trend")
    fig = go.Figure()
    for m in show_metrics:
        fig.add_trace(go.Scatter(x=view.index, y=view[m], name=LABELS.get(m, m),
                                 mode="lines", line=dict(width=2)))
    fig.add_trace(go.Scatter(x=view.index, y=view["roll14_load"], name="14-day rolling mean",
                             line=dict(dash="dash", color="#888", width=1.5)))
    strain_pts = view[view["strain"]]
    fig.add_trace(go.Scatter(x=strain_pts.index, y=strain_pts["total_load"],
                             mode="markers", name="Strain day",
                             marker=dict(color="red", size=6, symbol="x")))
    fig.update_layout(height=460, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.18),
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### System Load Composition")
    comp = view[["cbp_custody", "hhs_care"]].copy()
    comp.columns = ["CBP Custody", "HHS Care"]
    fig2 = px.area(comp, color_discrete_sequence=[C_CBP, C_HHS])
    fig2.update_layout(height=330, hovermode="x unified",
                       legend=dict(orientation="h", y=-0.25),
                       margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig2, use_container_width=True)

# ---------- TAB 2: CBP vs HHS ----------
with tab_cmp:
    st.markdown("### CBP Custody vs HHS Care")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view.index, y=view["cbp_custody"], name="CBP Custody",
                             line=dict(color=C_CBP, width=2)))
    fig.add_trace(go.Scatter(x=view.index, y=view["hhs_care"], name="HHS Care",
                             line=dict(color=C_HHS, width=2), yaxis="y2"))
    fig.update_layout(
        height=450, hovermode="x unified",
        yaxis=dict(title="CBP Custody", color=C_CBP),
        yaxis2=dict(title="HHS Care", color=C_HHS, overlaying="y", side="right"),
        legend=dict(orientation="h", y=-0.2),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### CBP Intake vs Transfers to HHS")
    fig = go.Figure()
    fig.add_trace(go.Bar(x=view.index, y=view["cbp_intake"], name="Intake",
                         marker_color=C_CBP, opacity=0.8))
    fig.add_trace(go.Bar(x=view.index, y=view["cbp_transfers"], name="Transfers out",
                         marker_color="#ff7f0e", opacity=0.8))
    fig.update_layout(barmode="group", height=380, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.25),
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Share of Total System Load")
    share = pd.DataFrame({
        "CBP share %": 100 * view["cbp_custody"] / view["total_load"],
        "HHS share %": 100 * view["hhs_care"] / view["total_load"],
    })
    st.dataframe(share.tail(10).style.format("{:.1f}"), use_container_width=True)

# ---------- TAB 3: NET INTAKE & BACKLOG ----------
with tab_net:
    st.markdown("### Net Daily Intake (Transfers − Discharges)")
    colors = [C_NET_POS if v >= 0 else C_NET_NEG for v in view["net_intake"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=view.index, y=view["net_intake"], marker_color=colors,
                         name="Net intake"))
    fig.add_trace(go.Scatter(x=view.index, y=view["roll7_net"], name="7-day avg",
                             line=dict(color="#333", width=2)))
    fig.add_trace(go.Scatter(x=view.index, y=view["roll14_net"], name="14-day avg",
                             line=dict(color="#999", width=1.5, dash="dash")))
    fig.add_hline(y=0, line=dict(color="black", width=1))
    fig.update_layout(height=420, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2),
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Cumulative Backlog (Σ Net Intake)")
    fig = go.Figure(go.Scatter(x=view.index, y=view["backlog"], fill="tozeroy",
                               line=dict(color="#9467bd", width=2)))
    fig.add_hline(y=0, line=dict(color="black", width=1))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Discharge Offset Ratio (rolling 14-day)")
    roll = view.copy()
    roll["offset"] = (roll["hhs_discharges"].rolling(14, min_periods=1).sum() /
                      roll["cbp_transfers"].rolling(14, min_periods=1).sum().replace(0, np.nan))
    fig = go.Figure(go.Scatter(x=roll.index, y=roll["offset"], line=dict(color="#17becf", width=2)))
    fig.add_hline(y=1.0, line=dict(color="green", dash="dash"),
                  annotation_text="Break-even (1.0)")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

# ---------- TAB 4: STRAIN & VOLATILITY ----------
with tab_strain:
    st.markdown("### Capacity Strain Windows")
    st.caption("**Strain** = 7-day net intake > 0 AND total load above its 14-day mean. "
               "**Relief** = the mirror condition.")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view.index, y=view["total_load"], name="Total Load",
                             line=dict(color=C_TOT, width=2)))
    fig.add_trace(go.Scatter(x=view.index, y=view["roll14_load"], name="14-day mean",
                             line=dict(color="#666", dash="dash")))
    fig.add_trace(go.Scatter(
        x=view.index, y=view["roll14_load"] + view["roll14_std"],
        line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=view.index, y=view["roll14_load"] - view["roll14_std"],
        fill="tonexty", fillcolor="rgba(150,150,150,0.15)",
        line=dict(width=0), name="±1 SD band"))
    st_pts = view[view["strain"]]
    fig.add_trace(go.Scatter(x=st_pts.index, y=st_pts["total_load"], mode="markers",
                             name="Strain", marker=dict(color="red", size=7, symbol="triangle-up")))
    rl_pts = view[view["relief"]]
    fig.add_trace(go.Scatter(x=rl_pts.index, y=rl_pts["total_load"], mode="markers",
                             name="Relief", marker=dict(color="green", size=7, symbol="triangle-down")))
    fig.update_layout(height=460, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.2),
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Daily Load Growth Distribution (%)")
        g = view["load_growth_pct"].dropna().clip(-15, 15)
        fig = px.histogram(g, nbins=45, color_discrete_sequence=["#8c564b"])
        fig.update_layout(height=320, showlegend=False,
                          xaxis_title="Day-over-day load change (%)",
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown("#### Monthly Load Volatility")
        mv = (daily["total_load"].pct_change().abs()
              .resample("MS").mean().mul(100).dropna())
        fig = px.bar(mv, color_discrete_sequence=["#e377c2"])
        fig.update_layout(height=320, showlegend=False,
                          yaxis_title="Mean |daily % change|",
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Top 10 Highest-Load Days in Window")
    top = view.nlargest(10, "total_load")[["total_load", "cbp_custody", "hhs_care",
                                            "net_intake", "strain"]]
    st.dataframe(top.style.format({"total_load": "{:,.0f}", "cbp_custody": "{:,.0f}",
                                   "hhs_care": "{:,.0f}", "net_intake": "{:+,.0f}"}),
                 use_container_width=True)

# ---------- TAB 5: FORECAST ----------
with tab_fc:
    st.markdown("### 30-Day Baseline Forecast — Total System Load")
    st.caption("**Illustrative only.** Naïve drift + day-of-week seasonal model on the last "
               "56 days. Not a substitute for a validated epidemiological/operational model.")

    horizon = st.slider("Forecast horizon (days)", 7, 60, 30)
    series = daily["total_load"].loc[:end].dropna()

    if len(series) < 30:
        st.warning("Need ≥ 30 days of history to forecast.")
    else:
        tail = series.iloc[-56:]
        x = np.arange(len(tail))
        slope, intercept = np.polyfit(x, tail.values, 1)
        resid = tail.values - (intercept + slope * x)
        wk = (pd.Series(resid, index=tail.index).groupby(tail.index.dayofweek).mean())
        wk = wk - wk.mean()

        fut = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
        fc = intercept + slope * (len(tail) + np.arange(horizon))
        fc = np.maximum(fc + wk.reindex(fut.dayofweek).values, 0)
        band = resid.std() * 1.645

        fig = go.Figure()
        hist = series.iloc[-120:]
        fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Actual",
                                 line=dict(color=C_TOT, width=2)))
        fig.add_trace(go.Scatter(x=fut, y=fc + band, line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fut, y=fc - band, fill="tonexty",
                                 fillcolor="rgba(44,160,44,0.15)", line=dict(width=0),
                                 name="90% band"))
        fig.add_trace(go.Scatter(x=fut, y=fc, name="Forecast",
                                 line=dict(color="#ff7f0e", width=2, dash="dash")))
        fig.update_layout(height=450, hovermode="x unified",
                          legend=dict(orientation="h", y=-0.2),
                          margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric(f"Forecast day +{horizon}", f"{fc[-1]:,.0f}")
        c2.metric("Implied change", f"{fc[-1] - series.iloc[-1]:+,.0f}")
        c3.metric("Drift (children/day)", f"{slope:+.2f}")

# ---------- TAB 6: DATA QUALITY ----------
with tab_dq:
    st.markdown("### Validation Report")
    qdf = pd.DataFrame({"Check": list(QR.keys()),
                        "Value": [fmt(v) for v in QR.values()]})
    st.dataframe(qdf, use_container_width=True, hide_index=True)

    st.info(
        "**Interpretation notes**\n\n"
        "• `Days transfers > CBP custody` is **not** an error — transfers are a *daily flow* "
        "against a *point-in-time stock*. The meaningful test is the stock-flow reconciliation "
        "MAE shown above.\n\n"
        "• **HHS reconciles tightly** (low MAE) → HHS load and discharge analytics are reliable.\n\n"
        "• **CBP reconciles loosely** → treat CBP custody counts as indicative; several CBP "
        "triplets repeat verbatim across distant dates (source-data artifact).\n\n"
        "• Missing calendar days are interpolated (`time` method) for charting; the `reported` "
        "flag preserves ground truth."
    )

    st.markdown("### Stock-Flow Reconciliation Residuals")
    st.caption("Residual = Actual(t) − [Actual(t−1) + Inflow(t) − Outflow(t)]. Zero = perfect accounting.")
    rc1, rc2 = st.columns(2)
    with rc1:
        fig = px.line(cbp_res.dropna().loc[start:end],
                      color_discrete_sequence=["#1f77b4"], title="CBP residual")
        fig.update_layout(height=300, showlegend=False,
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with rc2:
        fig = px.line(hhs_res.dropna().loc[start:end],
                      color_discrete_sequence=["#d62728"], title="HHS residual")
        fig.update_layout(height=300, showlegend=False,
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Missing Calendar Days")
    missing = pd.date_range(raw.date.min(), raw.date.max(), freq="D").difference(raw["date"])
    if len(missing):
        miss_df = pd.DataFrame({"Missing date": missing})
        miss_df["Weekday"] = miss_df["Missing date"].dt.day_name()
        st.write(f"**{len(missing)} missing days** across the span.")
        st.dataframe(miss_df["Weekday"].value_counts().rename("count").to_frame(),
                     use_container_width=True)
        st.dataframe(miss_df.tail(30), use_container_width=True, hide_index=True)
    else:
        st.success("No missing calendar days.")

    st.markdown("### Export")
    st.download_button("⬇️ Download processed daily dataset (CSV)",
                       daily.to_csv().encode("utf-8"),
                       "uac_processed_daily.csv", "text/csv")
    st.download_button("⬇️ Download KPI table (CSV)",
                       pd.DataFrame([kpis(view)]).T.rename(columns={0: "Value"})
                       .to_csv().encode("utf-8"),
                       "uac_kpis.csv", "text/csv")

# ============================================================
# FOOTER
# ============================================================
st.divider()
st.caption(
    "**Methodology:** Derived metrics follow the project specification — Total System Load, "
    "Net Daily Intake, Care Load Growth Rate, Backlog Indicator, rolling strain detection. "
    "KPIs: Total Children Under Care · Net Intake Pressure · Care Load Volatility Index · "
    "Backlog Accumulation Rate · Discharge Offset Ratio."
)
