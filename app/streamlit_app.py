from pathlib import Path
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ACCENT = "#5eead4"
VIOLET = "#a78bfa"
AMBER = "#fbbf24"
RED = "#fb7185"
NAVY = "#07111f"
CARD = "#0f1d31"
TEXT = "#eff6ff"
MUTED = "#95a8c2"

st.set_page_config(page_title="TipPulse NYC", page_icon="🚕", layout="wide", initial_sidebar_state="expanded")


def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    :root { --navy:#07111f; --card:#0f1d31; --teal:#5eead4; --violet:#a78bfa; --muted:#95a8c2; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp { background: radial-gradient(circle at 78% 8%,#182d4d 0,#07111f 38%,#050b15 100%); color:#eff6ff; }
    h1,h2,h3,h4 { font-family:'Space Grotesk',sans-serif; letter-spacing:-.02em; }
    h1 { font-size:2.25rem !important; } h2 { font-size:1.45rem !important; }
    [data-testid="stSidebar"] { background:linear-gradient(180deg,#091728 0%,#07111f 100%); border-right:1px solid #ffffff12; }
    [data-testid="stSidebar"] .block-container { padding-top:1.4rem; }
    .brand { display:flex; gap:.7rem; align-items:center; margin-bottom:1.2rem; }
    .brand-mark { width:42px;height:42px;border-radius:14px;display:grid;place-items:center;background:linear-gradient(135deg,#5eead4,#6366f1);font-size:1.4rem;box-shadow:0 8px 24px #5eead433; }
    .brand-title { font-family:'Space Grotesk';font-weight:700;font-size:1.2rem;line-height:1.0; }
    .brand-sub { color:#8ea4c1;font-size:.7rem;margin-top:.3rem; }
    .hero { min-height:235px;padding:2.3rem 2.6rem;border-radius:28px;background:linear-gradient(115deg,#112b4eeb 0%,#153b5ee8 48%,#30467de8 100%),url('assets/hero.svg') center/cover; border:1px solid #ffffff1c;box-shadow:0 22px 55px #0005;position:relative;overflow:hidden;margin-bottom:1.25rem; }
    .hero:after { content:''; position:absolute; width:240px;height:240px;border-radius:50%;right:-75px;top:-100px;background:#5eead420;filter:blur(5px); }
    .eyebrow { color:var(--teal);font-size:.75rem;text-transform:uppercase;letter-spacing:.16em;font-weight:700; }
    .hero h1 { font-size:3.3rem !important; margin:.35rem 0 .45rem; }
    .hero p { color:#c7d6ea;font-size:1.12rem;max-width:620px;margin:0; }
    .hero-badges { margin-top:1.35rem;display:flex;gap:.6rem;flex-wrap:wrap; }
    .badge { border:1px solid #ffffff24;background:#ffffff0e;padding:.38rem .7rem;border-radius:999px;font-size:.75rem;color:#d6e4f8; }
    .topbar { display:flex;justify-content:space-between;align-items:center;margin:.15rem 0 1rem;padding-bottom:.85rem;border-bottom:1px solid #ffffff15; }
    .topbar-note { color:var(--muted);font-size:.78rem; }
    .card { background:linear-gradient(145deg,#12243bd9,#0d192ad9);border:1px solid #ffffff16;border-radius:18px;padding:1.05rem 1.15rem;box-shadow:0 12px 30px #0002;margin-bottom:.9rem; }
    .chart-card { background:#0d1a2caa;border:1px solid #ffffff14;border-radius:18px;padding:.75rem .8rem .25rem;margin-bottom:1rem; }
    .insight { padding:.65rem .85rem;border-left:3px solid var(--teal);background:#5eead40d;color:#b9cadf;font-size:.83rem;border-radius:0 10px 10px 0;margin:.2rem .1rem .65rem; }
    .side-kpi { padding:.9rem .95rem;background:linear-gradient(150deg,#12233a,#0d192b);border:1px solid #ffffff15;border-radius:16px;margin-bottom:.7rem; }
    .side-kpi .value { font-family:'Space Grotesk';font-weight:700;font-size:1.55rem;color:#f8fbff; }
    .side-kpi .label { color:#91a6c2;font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;margin-top:.15rem; }
    .side-kpi .delta { color:var(--teal);font-size:.72rem;margin-top:.35rem; }
    .section-label { color:var(--muted);font-size:.72rem;text-transform:uppercase;letter-spacing:.12em;font-weight:700;margin:.9rem 0 .55rem; }
    .status-good { color:#5eead4;background:#5eead414;border:1px solid #5eead433;padding:.35rem .55rem;border-radius:8px;font-size:.74rem;display:inline-block; }
    .status-warn { color:#fbbf24;background:#fbbf2414;border:1px solid #fbbf2433;padding:.35rem .55rem;border-radius:8px;font-size:.74rem;display:inline-block; }
    .result-card { padding:1.5rem;border-radius:22px;background:linear-gradient(135deg,#0f3041,#183153);border:1px solid #5eead455;box-shadow:0 18px 45px #0004;text-align:center; }
    .result-number { font-family:'Space Grotesk';font-size:3.2rem;font-weight:700;color:var(--teal); }
    .footer { color:#6f849f;text-align:center;border-top:1px solid #ffffff12;padding:1.2rem 0 .2rem;margin-top:2rem;font-size:.72rem; }
    .stButton>button { border-radius:12px;border:1px solid #5eead466;background:#133448;color:white;font-weight:600; }
    .stButton>button:hover { border-color:var(--teal);background:#17465a; }
    div[data-testid="stMetric"] { background:#0f1d31;border:1px solid #ffffff14;border-radius:14px;padding:.7rem; }
    </style>
    """, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models/tip_propensity_pipeline.joblib")


@st.cache_data
def load_json(relative):
    return json.loads((ROOT / relative).read_text())


@st.cache_data
def load_table(relative):
    return pd.read_parquet(ROOT / relative)


@st.cache_data
def load_text(relative):
    return (ROOT / relative).read_text()


def fmt_int(value):
    return f"{int(value):,}"


def metric_card(label, value, delta="", icon="◆"):
    st.markdown(f'<div class="side-kpi"><div style="color:{ACCENT};font-size:.75rem">{icon}</div><div class="value">{value}</div><div class="label">{label}</div><div class="delta">{delta}</div></div>', unsafe_allow_html=True)


def page_header(title, kicker, note="Live artifacts only · raw trip rows stay offline"):
    st.markdown(f'<div class="topbar"><div><div class="eyebrow">{kicker}</div><h1 style="margin:.2rem 0 0">{title}</h1></div><div class="topbar-note">{note}</div></div>', unsafe_allow_html=True)


def chart_card(title, fig, what, why):
    st.markdown(f'<div class="chart-card"><h3 style="margin:.25rem 0 .2rem;font-size:1.02rem">{title}</h3>', unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False, "responsive": True})
    st.markdown(f'<div class="insight"><b>What this shows:</b> {what}<br><b>Why it matters:</b> {why}</div></div>', unsafe_allow_html=True)


def theme_fig(fig, height=330):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#d7e4f5", height=height, margin=dict(l=18,r=18,t=40,b=18), legend=dict(orientation="h",y=1.08,x=0))
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#ffffff12", zeroline=False)
    return fig


def sidebar(meta, active):
    st.sidebar.markdown('<div class="brand"><div class="brand-mark">🚕</div><div><div class="brand-title">TipPulse NYC</div><div class="brand-sub">TAXI INTELLIGENCE SUITE</div></div></div>', unsafe_allow_html=True)
    st.sidebar.markdown('<div class="section-label">Workspace</div>', unsafe_allow_html=True)
    nav = ["⌂  Overview", "▦  Data Explorer", "◒  EDA Dashboard", "◈  Model Comparison", "⚠  Reliability", "✦  Explainability", "➜  Live Prediction", "ⓘ  Methodology"]
    selected = st.sidebar.radio("Navigation", nav, index=nav.index(active), label_visibility="collapsed")
    st.sidebar.markdown('<div class="section-label">Dataset snapshot</div>', unsafe_allow_html=True)
    metric_card("Raw rows", fmt_int(meta["raw_rows"]), "Complete monthly file", "▤")
    metric_card("Clean rows", fmt_int(meta["clean_rows"]), "77.3% retained", "✓")
    metric_card("High-tip rate", f'{meta["target_balance"]:.1%}', "Operational label", "●")
    st.sidebar.markdown('<div class="status-good">● Pipeline healthy</div>', unsafe_allow_html=True)
    st.sidebar.markdown('<div class="footer">TLC January 2023 · v1.0<br>Scores are descriptive, not causal.</div>', unsafe_allow_html=True)
    return selected


def overview(meta):
    st.markdown('<div class="hero"><div class="eyebrow">NYC YELLOW TAXI · ML OPERATIONS</div><h1>TipPulse NYC</h1><p>Evidence-led tip propensity intelligence for a city that never stops moving.</p><div class="hero-badges"><span class="badge">3.06M full rows</span><span class="badge">Leakage-safe</span><span class="badge">Chronological test</span><span class="badge">Live model scoring</span></div></div>', unsafe_allow_html=True)
    left, center = st.columns([.9, 3.1], gap="large")
    with left:
        metric_card("Raw trips", fmt_int(meta["raw_rows"]), "January 2023 · full file", "▤")
        metric_card("Clean trips", fmt_int(meta["clean_rows"]), "After quality rules", "✓")
        metric_card("Final ROC-AUC", "0.620", "Untouched test period", "◈")
        metric_card("Best model", "LightGBM", "Tuned candidate", "✦")
    with center:
        st.markdown('<div class="section-label">Executive view</div>', unsafe_allow_html=True)
        st.markdown('<div class="card"><h2 style="margin:.1rem 0 .45rem">A practical score for operational questions</h2><p style="color:#b8c9dd;line-height:1.6">TipPulse estimates whether a credit-card trip reaches a 20% tip rate. It helps analysts explore how timing, distance, duration and location relate to tipping while keeping post-trip settlement fields out of the feature set.</p><div style="display:flex;gap:.6rem;flex-wrap:wrap;margin-top:1rem"><span class="status-good">✓ Full-data training</span><span class="status-good">✓ Test set used once</span><span class="status-warn">! Monitor drift</span></div></div>', unsafe_allow_html=True)
        h=load_table("data/processed/hourly_aggregate.parquet")
        fig=theme_fig(px.area(h,x="pickup_hour",y="trips",title="Trip pulse across the day",color_discrete_sequence=[ACCENT]),260)
        chart_card("Demand rhythm",fig,"Trip volume rises and falls materially by pickup hour.","Time features are useful for segmentation, but the pattern is descriptive rather than causal.")
    st.markdown('<div class="section-label">How the system works</div>', unsafe_allow_html=True)
    cols=st.columns(4)
    steps=[("01","Official data","TLC Parquet"),("02","Quality layer","Polars rules"),("03","Model layer","3 classifiers"),("04","Decision layer","Score + XAI")]
    for c,(n,t,d) in zip(cols,steps): c.markdown(f'<div class="card"><div style="color:{ACCENT};font-size:.75rem">{n}</div><h3 style="margin:.35rem 0 .2rem">{t}</h3><span style="color:{MUTED};font-size:.82rem">{d}</span></div>',unsafe_allow_html=True)


def data_explorer(meta):
    page_header("Data Explorer", "DATA QUALITY / FULL-DATA EVIDENCE")
    quality=load_table("data/processed/hourly_aggregate.parquet")
    left, center = st.columns([.9,3.1],gap="large")
    with left:
        metric_card("Rows before", fmt_int(meta["raw_rows"]), "Official raw file", "▤")
        metric_card("Rows after", fmt_int(meta["clean_rows"]), "Quality rules applied", "✓")
        metric_card("Retained", f'{meta["clean_rows"]/meta["raw_rows"]:.1%}', "No random sampling", "↗")
        metric_card("Runtime", "57.2s", "Pipeline end-to-end", "◷")
    with center:
        st.markdown('<div class="card"><h3>Compact explorer controls</h3>',unsafe_allow_html=True)
        min_trips,max_trips=st.slider("Minimum hourly trip volume",0,int(quality.trips.max()),(0,int(quality.trips.max())),key="explorer_filter")
        view=quality[quality.trips.between(min_trips,max_trips)]
        st.markdown('</div>',unsafe_allow_html=True)
        chart_card("Quality-safe hourly table",theme_fig(px.bar(view,x="pickup_hour",y="trips",color="high_tip_rate",color_continuous_scale="Tealgrn",title="Trips and high-tip rate",labels={"pickup_hour":"Pickup hour","trips":"Trips"}),300),"The app reads only a 24-row precomputed aggregate.","Fast startup is preserved without loading the 2M+ raw trip file.")
        st.dataframe(view.style.format({"trips":"{:,.0f}","high_tip_rate":"{:.1%}"}),use_container_width=True,hide_index=True)


def eda(meta):
    page_header("EDA Dashboard", "EXPLORATION / PATTERN DISCOVERY")
    h=load_table("data/processed/hourly_aggregate.parquet"); d=load_table("data/processed/dow_aggregate.parquet"); r=load_table("data/processed/route_aggregate.parquet")
    left, center=st.columns([.9,3.1],gap="large")
    with left:
        metric_card("Time features", "4", "Hour · day · weekday · month", "◷")
        metric_card("Routes", fmt_int(len(r)), "Precomputed route pairs", "⌁")
        metric_card("Top route volume", fmt_int(r.trips.max()), "Compact aggregate", "↗")
        metric_card("Visual sample", "100K", "SHAP / heavy plots only", "✦")
    with center:
        tab1,tab2,tab3=st.tabs(["Temporal pulse","Route intelligence","Distribution notes"])
        with tab1:
            a,b=st.columns(2)
            with a: chart_card("Trip volume by hour",theme_fig(px.bar(h,x="pickup_hour",y="trips",color_discrete_sequence=[VIOLET],title="",labels={"pickup_hour":"Pickup hour","trips":"Trips"}),320),"Demand is not uniform throughout the day.","Time-aware features capture operational context.")
            with b: chart_card("High-tip rate by weekday",theme_fig(px.line(d,x="pickup_dow",y="high_tip_rate",markers=True,color_discrete_sequence=[ACCENT],title="",labels={"pickup_dow":"Weekday","high_tip_rate":"Rate"}),320),"The outcome rate varies across weekdays.","Segment review should control for route and trip mix before action.")
        with tab2:
            route=r.copy(); route["route"]=route.pickup_zone.astype(str)+" → "+route.dropoff_zone.astype(str)
            fig=theme_fig(px.treemap(route,names="route",values="trips",color="high_tip_rate",color_continuous_scale="Tealgrn",title="Route volume treemap"),500)
            chart_card("Route volume and rate",fig,"Larger tiles represent more observed trips; color represents high-tip rate.","Geographic features are informative but can proxy neighborhood context.")
        with tab3:
            st.markdown('<div class="card"><h3>Three evidence-based insights</h3><ol style="color:#b9cadf;line-height:1.8"><li>Trip demand has a clear intraday pulse, supporting pickup-hour features.</li><li>High-tip rate shifts across weekdays, supporting calendar features and drift monitoring.</li><li>Route mix is heterogeneous, supporting pickup/drop-off zones while requiring bias review.</li></ol></div>',unsafe_allow_html=True)


def model_comparison(meta):
    page_header("Model Comparison", "MODEL LAB / VALIDATION FIRST")
    rows=load_json("reports/metrics.json"); df=pd.DataFrame([x for x in rows if x.get("split")=="validation"])
    left,center=st.columns([.9,3.1],gap="large")
    with left:
        best=df.loc[df.roc_auc.idxmax()]
        metric_card("Best ROC-AUC", f'{best.roc_auc:.3f}', "Validation", "↗")
        metric_card("Best model", "LightGBM", "Tuned final artifact", "✦")
        metric_card("Models", "3 + tuned", "Fair comparison", "◈")
        metric_card("Test use", "Once", "No peeking", "✓")
    with center:
        chart_card("Validation ranking",theme_fig(px.bar(df,x="model",y="roc_auc",color="model",color_discrete_sequence=[ACCENT,VIOLET,AMBER],title="",labels={"roc_auc":"ROC-AUC","model":"Model"}),330),"LightGBM and HistGradientBoosting outperform the linear baseline.","The selected model balances ranking quality and training speed.")
        st.markdown('<div class="card"><h3>Baseline → tuned evidence</h3>',unsafe_allow_html=True)
        st.dataframe(df.round(4),use_container_width=True,hide_index=True)
        st.markdown('</div>',unsafe_allow_html=True)


def reliability(meta):
    page_header("Error Analysis & Reliability", "TRUST / RISK MONITORING")
    rows=load_json("reports/metrics.json"); test=[x for x in rows if x.get("split")=="test_once"][0]
    left,center=st.columns([.9,3.1],gap="large")
    with left:
        metric_card("Test ROC-AUC", f'{test["roc_auc"]:.3f}', "Untouched period", "◈")
        metric_card("Brier score", f'{test["brier"]:.3f}', "Lower is better", "●")
        metric_card("Recall", f'{test["recall"]:.1%}', "Threshold 0.5", "↗")
        metric_card("False positives", fmt_int(test["confusion_matrix"][0][1]), "Threshold trade-off", "!")
    with center:
        a,b=st.columns(2)
        with a:
            cm=np.array(test["confusion_matrix"]); fig=theme_fig(go.Figure(go.Heatmap(z=cm,text=cm,texttemplate="%{text}",colorscale=[[0,"#112b43"],[1,"#5eead4"]],showscale=False)),330); fig.update_layout(title="Confusion matrix",xaxis_title="Predicted",yaxis_title="Actual"); chart_card("Final test confusion matrix",fig,"The model catches most positives but creates many false positives at threshold 0.5.","Ranking use may be preferable to a binary action.")
        with b:
            validation=pd.DataFrame([x for x in rows if x.get("split")=="validation"])
            fig=theme_fig(px.bar(validation,x="model",y="brier",color="model",color_discrete_sequence=[ACCENT,VIOLET,AMBER],title="Recorded validation Brier score"),330); chart_card("Score quality",fig,"Lower Brier score means better probability quality on validation data.","The app calls outputs scores, not guarantees; recalibrate on a later labeled period before deployment.")
        st.warning("Reliability guardrail: monitor temporal drift, segment performance, and calibration before using this score for decisions.")


def xai(meta):
    page_header("Explainability", "XAI / MODEL ASSOCIATIONS")
    imp=pd.read_csv(ROOT/"reports/feature_importance.csv").sort_values("importance")
    left,center=st.columns([.9,3.1],gap="large")
    with left:
        metric_card("Features", fmt_int(len(imp)), "Operational schema", "✦")
        metric_card("SHAP sample", "100K", "Heavy step only", "▤")
        metric_card("Top driver", imp.iloc[-1]["feature"], "Global association", "↗")
        metric_card("Model", "LightGBM", "TreeExplainer", "◈")
    with center:
        fig=theme_fig(px.bar(imp,x="importance",y="feature",orientation="h",color="importance",color_continuous_scale="Tealgrn",title="Global SHAP importance"),430)
        chart_card("What drives the score?",fig,"Duration, distance and zones have the strongest average absolute SHAP associations.","These are associations in administrative data, not causal effects or passenger judgments.")
        st.markdown('<div class="card"><h3>Plain-language reading</h3><p style="color:#b9cadf">The model relies most on trip context: how long the trip lasts, how far it travels, and where it begins and ends. Zone variables may encode neighborhood and demand differences, so fairness review is required before high-impact use.</p></div>',unsafe_allow_html=True)


def validate_payload(payload):
    errors=[]
    required=["passenger_count","trip_distance","duration_min","pickup_hour","pickup_dow","pickup_day","pickup_zone","dropoff_zone","airport_trip","store_and_fwd_flag"]
    for key in required:
        if key not in payload or payload[key] is None or (isinstance(payload[key],str) and not payload[key].strip()): errors.append(f"Missing required field: {key}")
    if errors: return errors
    ranges={"passenger_count":(1,8),"trip_distance":(.01,200),"duration_min":(1,360),"pickup_hour":(0,23),"pickup_dow":(1,7),"pickup_day":(1,31),"pickup_zone":(1,265),"dropoff_zone":(1,265)}
    for key,(lo,hi) in ranges.items():
        try:
            value=float(payload[key])
            if not lo <= value <= hi: errors.append(f"{key} must be between {lo} and {hi}.")
        except (TypeError,ValueError): errors.append(f"{key} must be numeric.")
    return errors


def local_shap_row(bundle, X):
    try:
        import shap
        values=shap.TreeExplainer(bundle["pipeline"])(X).values[0]
        return pd.DataFrame({"feature":bundle["features"],"impact":values}).sort_values("impact")
    except Exception:
        return pd.DataFrame()


def prediction():
    page_header("Live Prediction", "DECISION STUDIO / VALIDATED INPUT")
    left,center=st.columns([.9,3.1],gap="large")
    with left:
        metric_card("Model", "LightGBM", "Saved pipeline", "✦")
        metric_card("Schema", "10", "Required features", "✓")
        metric_card("Output", "Score", "Not a guarantee", "●")
        st.markdown('<div class="status-good">● Input guardrails active</div>',unsafe_allow_html=True)
    with center:
        st.markdown('<div class="card"><h3>Describe a trip at pickup time</h3><p style="color:#95a8c2">Settlement amounts and tip fields are intentionally not accepted.</p>',unsafe_allow_html=True)
        with st.form("prediction_form",clear_on_submit=False):
            c1,c2,c3=st.columns(3)
            passenger=c1.number_input("Passenger count",min_value=1,max_value=8,value=1,help="Whole number, 1–8")
            distance=c2.number_input("Distance (miles)",min_value=.01,max_value=200.,value=2.,help="Positive, 0.01–200")
            duration=c3.number_input("Duration (minutes)",min_value=1.,max_value=360.,value=15.,help="Positive, 1–360")
            hour=c1.slider("Pickup hour",0,23,12); dow=c2.slider("Pickup weekday",1,7,3); day=c3.slider("Pickup day",1,31,15)
            pu=c1.number_input("Pickup zone ID",1,265,161); do=c2.number_input("Drop-off zone ID",1,265,236); airport=c3.checkbox("Airport / special rate")
            submit=st.form_submit_button("Score this trip  →",use_container_width=True)
        st.markdown('</div>',unsafe_allow_html=True)
        if submit:
            payload={"passenger_count":passenger,"trip_distance":distance,"duration_min":duration,"pickup_hour":hour,"pickup_dow":dow,"pickup_day":day,"pickup_zone":pu,"dropoff_zone":do,"airport_trip":int(airport),"store_and_fwd_flag":0}
            errors=validate_payload(payload)
            if errors:
                for error in errors: st.error(error)
            else:
                bundle=load_model(); X=pd.DataFrame([payload],columns=bundle["features"]); p=float(bundle["pipeline"].predict_proba(X)[:,1][0])
                result="Higher-tip propensity" if p>=.5 else "Lower-tip propensity"
                fig=go.Figure(go.Indicator(mode="gauge+number",value=p*100,number={"suffix":"%","font":{"color":ACCENT,"size":42}},gauge={"axis":{"range":[0,100]},"bar":{"color":ACCENT},"steps":[{"range":[0,50],"color":"#18283a"},{"range":[50,100],"color":"#173d42"}]})); fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",height=280,margin=dict(l=20,r=20,t=25,b=0))
                st.markdown(f'<div class="result-card"><div class="eyebrow">MODEL OUTPUT</div><div class="result-number">{p:.1%}</div><h2 style="margin:.15rem 0">{result}</h2><span class="status-good">Score · threshold 50%</span></div>',unsafe_allow_html=True)
                st.plotly_chart(fig,use_container_width=True,config={"displaylogo":False})
                shap_row=local_shap_row(bundle,X)
                if not shap_row.empty: chart_card("Local explanation",theme_fig(px.bar(shap_row,x="impact",y="feature",orientation="h",color="impact",color_continuous_scale="Tealgrn",title="Why this score?"),360),"Bars show local feature contributions for this trip.","Local explanations support review, but they do not prove causality.")
                out=X.copy(); out["high_tip_score"]=p; out["generated_at_utc"]=datetime.utcnow().isoformat(); st.download_button("Download prediction CSV",out.to_csv(index=False),"tippulse_prediction.csv","text/csv")


def methodology(meta):
    page_header("Methodology & Provenance", "TRUST CENTER / DOCUMENTATION")
    left,center=st.columns([.9,3.1],gap="large")
    with left:
        metric_card("Source", "NYC TLC", "Official Parquet", "▤")
        metric_card("Rows", fmt_int(meta["raw_rows"]), "January 2023", "✓")
        metric_card("Split", "70/15/15", "Chronological", "◷")
        metric_card("Leakage", "Blocked", "Settlement fields removed", "●")
    with center:
        st.markdown('<div class="card"><h2>Method in plain language</h2>',unsafe_allow_html=True)
        st.markdown(load_text("DATA_PROVENANCE.md"))
        st.markdown('</div>',unsafe_allow_html=True)
        st.markdown('<div class="card"><h3>Deployment note</h3><p style="color:#b9cadf">This dashboard reads only the saved model, metadata, metrics, XAI output and small aggregate Parquet files. It never loads the raw 2M+ row dataset at startup.</p></div>',unsafe_allow_html=True)


inject_css()
meta=load_json("models/metadata.json")
active=sidebar(meta,"⌂  Overview")
if active=="⌂  Overview": overview(meta)
elif active=="▦  Data Explorer": data_explorer(meta)
elif active=="◒  EDA Dashboard": eda(meta)
elif active=="◈  Model Comparison": model_comparison(meta)
elif active=="⚠  Reliability": reliability(meta)
elif active=="✦  Explainability": xai(meta)
elif active=="➜  Live Prediction": prediction()
else: methodology(meta)
