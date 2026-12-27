"""HomeValue — interactive house-value estimation and data exploration app."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.data import FEATURE_COLUMNS, FEATURE_LABELS, load_housing_data
from src.model import load_model, save_metrics, save_model, train_and_evaluate
from src.paths import METRICS_PATH, MODEL_PATH

st.set_page_config(
    page_title="HomeValue | Property Intelligence",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Visual system: dark glass surfaces, restrained motion and responsive layout.
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
    :root { --ink:#eaf2ff; --muted:#91a4bd; --line:rgba(148,180,214,.16);
            --cyan:#64e4e8; --blue:#77a9ff; --panel:rgba(15,29,49,.78); }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    .stApp {
      background:
        radial-gradient(ellipse at 12% 2%, rgba(42,104,160,.25), transparent 34%),
        radial-gradient(ellipse at 88% 14%, rgba(33,151,159,.14), transparent 30%),
        linear-gradient(145deg,#07111f 0%,#0a1728 48%,#07111d 100%);
      color:var(--ink);
    }
    [data-testid="stHeader"] { background:rgba(5,13,24,.72); backdrop-filter:blur(18px); }
    [data-testid="stSidebar"] { background:rgba(7,17,31,.94); border-right:1px solid var(--line); }
    [data-testid="stSidebar"] > div { padding-top:1.3rem; }
    .block-container { max-width:1420px; padding-top:2rem; padding-bottom:3rem; }
    h1,h2,h3 { font-family:'Manrope','DM Sans',sans-serif; letter-spacing:-.035em; color:#f4f8ff; }
    p, label, li { color:#c5d2e3; }
    .brand { display:flex; align-items:center; gap:12px; padding:5px 4px 20px; }
    .brand-mark { width:42px;height:42px;border-radius:14px;display:grid;place-items:center;
      background:linear-gradient(135deg,#7cf0e5,#719cff); color:#071525;font-size:23px;
      box-shadow:0 8px 30px rgba(93,211,226,.22); }
    .brand-name {font:800 19px Manrope,sans-serif;color:#f2f7ff;letter-spacing:-.6px;}
    .brand-sub {font-size:10px;letter-spacing:2px;text-transform:uppercase;color:#8298b4;}
    .eyebrow { color:#72dfe4; font-size:11px; font-weight:800; letter-spacing:2.3px; text-transform:uppercase; }
    .hero { position:relative; overflow:hidden; padding:34px 36px; border:1px solid rgba(132,177,220,.22);
      border-radius:26px; background:linear-gradient(112deg,rgba(20,48,78,.96),rgba(13,39,60,.88) 58%,rgba(19,70,79,.72));
      box-shadow:0 22px 70px rgba(0,0,0,.20); margin:4px 0 22px; animation:rise .65s ease both; }
    .hero:after {content:"";position:absolute;width:300px;height:300px;right:-65px;top:-150px;border-radius:50%;
      border:1px solid rgba(116,228,232,.18);box-shadow:0 0 0 34px rgba(116,228,232,.025),0 0 0 70px rgba(116,228,232,.02);}
    .hero h1 {font-size:clamp(30px,4vw,47px);margin:7px 0 7px;line-height:1.1;}
    .hero p {max-width:650px;color:#b9ccdf;font-size:15px;margin:0;}
    .hero-pill {display:inline-flex;gap:7px;align-items:center;border:1px solid rgba(119,226,223,.25);
      background:rgba(86,204,202,.08);color:#9af0e8;border-radius:30px;padding:6px 11px;font-size:11px;font-weight:700;}
    .dot {width:7px;height:7px;background:#68e2b8;border-radius:50%;box-shadow:0 0 12px #68e2b8;}
    .glass-card {background:linear-gradient(145deg,rgba(22,42,66,.88),rgba(13,27,46,.78));
      border:1px solid var(--line);border-radius:18px;padding:18px 20px;min-height:112px;
      box-shadow:0 12px 35px rgba(0,0,0,.12);transition:transform .22s ease,border-color .22s ease;}
    .glass-card:hover {transform:translateY(-3px);border-color:rgba(100,228,232,.35);}
    .card-label {font-size:11px;letter-spacing:1.2px;text-transform:uppercase;color:#8fa6c0;font-weight:700;}
    .card-value {font:800 25px Manrope,sans-serif;color:#f4f8ff;margin-top:8px;}
    .card-note {font-size:11px;color:#8298b2;margin-top:4px;}
    .section-head {display:flex;align-items:end;justify-content:space-between;margin:26px 0 13px;}
    .section-head h2 {font-size:22px;margin:3px 0 0;}
    .section-note {font-size:12px;color:#8298b2;}
    .soft-panel {background:rgba(13,28,47,.65);border:1px solid var(--line);border-radius:18px;padding:20px;}
    .result-panel {background:linear-gradient(120deg,rgba(20,70,79,.9),rgba(23,50,82,.92));
      border:1px solid rgba(100,228,232,.3);border-radius:22px;padding:24px;box-shadow:0 18px 45px rgba(0,0,0,.2);}
    .result-number {font:800 clamp(30px,4vw,43px) Manrope,sans-serif;color:#9cf2e8;letter-spacing:-1.5px;}
    .tiny {font-size:11px;color:#8da4bd;}
    div[data-testid="stMetric"] {background:rgba(17,36,58,.7);border:1px solid var(--line);padding:14px 16px;border-radius:15px;}
    div[data-testid="stMetricLabel"] {color:#9bb0c8;}
    div[data-testid="stMetricValue"] {color:#f4f8ff;font-family:Manrope,sans-serif;}
    .stButton button, .stDownloadButton button, .stFormSubmitButton button {
      border-radius:12px!important;border:1px solid rgba(115,213,224,.32)!important;
      background:linear-gradient(110deg,#6ee3dc,#86adff)!important;color:#071525!important;
      font-weight:800!important;min-height:43px;transition:transform .2s ease,filter .2s ease;}
    .stButton button:hover,.stDownloadButton button:hover,.stFormSubmitButton button:hover {transform:translateY(-2px);filter:brightness(1.08);}
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, .stSlider [data-baseweb="slider"] {border-radius:10px;}
    div[data-testid="stTabs"] button {color:#a9bdd3;font-weight:700;}
    div[data-testid="stTabs"] button[aria-selected="true"] {color:#7ce7e1;border-bottom-color:#7ce7e1;}
    [data-testid="stDataFrame"] {border:1px solid var(--line);border-radius:14px;overflow:hidden;}
    .footer {border-top:1px solid var(--line);margin-top:40px;padding-top:18px;color:#7187a2;font-size:11px;}
    @keyframes rise {from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
    @media (prefers-reduced-motion: reduce) { *,*:before,*:after {animation:none!important;transition:none!important;} }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading the California Housing dataset...")
def get_data() -> pd.DataFrame:
    return load_housing_data()


@st.cache_resource(show_spinner="Preparing the machine-learning model...")
def get_model_and_metrics():
    if MODEL_PATH.exists():
        fitted_model = load_model(MODEL_PATH)
        saved_metrics = (
            json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            if METRICS_PATH.exists()
            else None
        )
        return fitted_model, saved_metrics
    fitted_model, saved_metrics = train_and_evaluate(get_data())
    save_model(fitted_model, MODEL_PATH)
    save_metrics(saved_metrics, METRICS_PATH)
    return fitted_model, saved_metrics


try:
    data = get_data()
    model, metrics = get_model_and_metrics()
except Exception as exc:
    st.error("HomeValue could not prepare its dataset or model. Please retry shortly.")
    st.exception(exc)
    st.stop()

# Sidebar navigation and project status.
with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-mark">⌂</div><div><div class="brand-name">HomeValue</div><div class="brand-sub">Property intelligence</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="eyebrow">Workspace</div>', unsafe_allow_html=True)
    pages = ["Overview", "Price estimator", "Explore dataset", "Model insights", "About"]
    jump_to = st.session_state.pop("page_jump", "Overview")
    page = st.radio(
        "Navigate",
        pages,
        index=pages.index(jump_to) if jump_to in pages else 0,
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**MODEL STATUS**")
    st.markdown("🟢  Pipeline ready")
    st.caption("California Housing · Linear Regression")
    st.caption(f"{len(data):,} neighbourhood records · 8 input features")
    st.divider()
    st.markdown("**QUICK LINKS**")
    st.markdown("[GitHub repository ↗](https://github.com/lingesh-130208/House-Price-Prediction)")
    st.markdown("[Project documentation ↗](https://github.com/lingesh-130208/House-Price-Prediction/tree/main/docs)")
    st.caption("Built for learning and portfolio demonstration.")

# Consistent hero across pages.
st.markdown(
    """
    <div class="hero">
      <div class="hero-pill"><span class="dot"></span> MACHINE LEARNING WORKSPACE</div>
      <div class="eyebrow" style="margin-top:18px;">Understand the neighbourhood. Estimate the value.</div>
      <h1>Property insights,<br>made intelligent.</h1>
      <p>Explore real California neighbourhood data and generate an instant, explainable baseline estimate with a reproducible machine-learning pipeline.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def metric_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f'<div class="glass-card"><div class="card-label">{label}</div><div class="card-value">{value}</div><div class="card-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


if page == "Overview":
    st.markdown('<div class="section-head"><div><div class="eyebrow">LIVE SNAPSHOT</div><h2>Your housing data at a glance</h2></div><div class="section-note">California Housing benchmark</div></div>', unsafe_allow_html=True)
    kpis = st.columns(4)
    with kpis[0]:
        metric_card("Neighbourhood records", f"{len(data):,}", "Rows available for analysis")
    with kpis[1]:
        metric_card("Model features", "08", "Numerical input variables")
    with kpis[2]:
        metric_card("Test R²", f"{metrics['r2']:.3f}" if metrics else "N/A", "Held-out test performance")
    with kpis[3]:
        metric_card("Test MAE", f"${metrics['mae'] * 100000:,.0f}" if metrics else "N/A", "Average absolute error · USD")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown('<div class="section-head"><div><div class="eyebrow">DATA STORY</div><h2>What influences value?</h2></div></div>', unsafe_allow_html=True)
        corr = data.corr(numeric_only=True)["MedHouseVal"].drop("MedHouseVal").sort_values()
        st.bar_chart(corr, horizontal=True, height=320)
        st.caption("Pearson correlation with median neighbourhood house value. Correlation does not imply causation.")
    with right:
        st.markdown('<div class="section-head"><div><div class="eyebrow">GET STARTED</div><h2>Explore HomeValue</h2></div></div>', unsafe_allow_html=True)
        st.markdown('<div class="soft-panel"><h3>🏡 Estimate a value</h3><p>Adjust eight neighbourhood attributes and generate a model estimate.</p></div>', unsafe_allow_html=True)
        if st.button("Open price estimator →", width="stretch"):
            st.session_state["page_jump"] = "Price estimator"
            st.rerun()
        st.markdown('<div class="soft-panel"><h3>📊 Explore the dataset</h3><p>Filter records, inspect distributions and view geographic patterns.</p></div>', unsafe_allow_html=True)
        if st.button("Explore the data →", width="stretch"):
            st.session_state["page_jump"] = "Explore dataset"
            st.rerun()
    st.markdown('<div class="section-head"><div><div class="eyebrow">DATA PREVIEW</div><h2>Sample neighbourhood records</h2></div></div>', unsafe_allow_html=True)
    st.dataframe(data.head(8).round(3), width="stretch", hide_index=True)

elif page == "Price estimator":
    st.markdown('<div class="section-head"><div><div class="eyebrow">INTERACTIVE PREDICTION</div><h2>Build your neighbourhood profile</h2></div><div class="section-note">Inputs start at dataset medians</div></div>', unsafe_allow_html=True)
    st.info("This model estimates historical California neighbourhood median values. It is not a live listing valuation or a quote for a specific property.")
    defaults = data[FEATURE_COLUMNS].median()
    bounds = {
        "MedInc": (0.5, 15.0, 0.1), "HouseAge": (1.0, 52.0, 1.0),
        "AveRooms": (1.0, 20.0, 0.1), "AveBedrms": (0.1, 10.0, 0.1),
        "Population": (1.0, 40000.0, 10.0), "AveOccup": (1.0, 100.0, 0.1),
        "Latitude": (32.0, 42.0, 0.01), "Longitude": (-125.0, -114.0, 0.01),
    }
    with st.form("prediction_form"):
        st.markdown("#### Household & neighbourhood")
        cols = st.columns(2)
        values = {}
        for index, feature in enumerate(FEATURE_COLUMNS):
            low, high, step = bounds[feature]
            default = float(min(max(defaults[feature], low), high))
            values[feature] = cols[index % 2].slider(
                FEATURE_LABELS[feature], min_value=float(low), max_value=float(high),
                value=default, step=float(step), key=f"input_{feature}",
                help=f"Dataset range: {data[feature].min():.2f} to {data[feature].max():.2f}",
            )
        submitted = st.form_submit_button("✨  Generate house value estimate", width="stretch")
    if submitted:
        input_frame = pd.DataFrame([values], columns=FEATURE_COLUMNS)
        prediction = float(model.predict(input_frame)[0])
        predicted_usd = prediction * 100000
        st.success("Your neighbourhood estimate is ready.")
        st.markdown(
            f'<div class="result-panel"><div class="eyebrow">MODEL ESTIMATE</div><div class="result-number">${predicted_usd:,.0f}</div><div style="color:#c0d7e7;margin-top:5px;">Estimated median neighbourhood house value</div><div class="tiny" style="margin-top:14px;">Prediction output: {prediction:.3f} × $100,000 · Linear Regression</div></div>',
            unsafe_allow_html=True,
        )
        if prediction >= 5:
            st.warning("The estimate is at or above the dataset's upper target cap. Interpret it cautiously.")
        st.markdown("#### Your submitted profile")
        st.dataframe(pd.DataFrame([values]).rename(columns=FEATURE_LABELS).round(2), width="stretch", hide_index=True)
        result = {**values, "predicted_value_usd": predicted_usd, "model": "Linear Regression"}
        st.download_button(
            "⬇ Download prediction report (CSV)",
            data=pd.DataFrame([result]).to_csv(index=False).encode("utf-8"),
            file_name="homevalue_prediction.csv", mime="text/csv", width="stretch",
        )
        st.caption("The displayed estimate is a model output, not a guaranteed sale price, appraisal or financial recommendation.")
    else:
        st.markdown('<div class="soft-panel"><b>How to use the estimator</b><p>Move the sliders to describe a neighbourhood, then generate an estimate. Start with the median values to see a typical dataset profile.</p></div>', unsafe_allow_html=True)

elif page == "Explore dataset":
    st.markdown('<div class="section-head"><div><div class="eyebrow">DATA EXPLORER</div><h2>Explore neighbourhood patterns</h2></div><div class="section-note">Filter · inspect · download</div></div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    income_min, income_max = float(data.MedInc.min()), float(data.MedInc.max())
    income_range = f1.slider("Median income range", income_min, income_max, (income_min, income_max), step=0.1)
    age_range = f2.slider("House age range", 1.0, 52.0, (1.0, 52.0), step=1.0)
    target_range = f3.slider("Median value range (× $100k)", float(data.MedHouseVal.min()), float(data.MedHouseVal.max()), (float(data.MedHouseVal.min()), float(data.MedHouseVal.max())), step=0.05)
    filtered = data[
        data.MedInc.between(*income_range)
        & data.HouseAge.between(*age_range)
        & data.MedHouseVal.between(*target_range)
    ]
    st.markdown(f"**{len(filtered):,}** records match your filters out of **{len(data):,}**.")
    a, b, c = st.columns(3)
    a.metric("Filtered records", f"{len(filtered):,}")
    b.metric("Average median value", f"${filtered.MedHouseVal.mean() * 100000:,.0f}" if not filtered.empty else "—")
    c.metric("Average income feature", f"{filtered.MedInc.mean():.2f}" if not filtered.empty else "—")
    tab_table, tab_charts, tab_map = st.tabs(["📋 Records", "📈 Distributions", "🗺️ Geographic view"])
    with tab_table:
        st.dataframe(filtered.head(1000).round(3), width="stretch", hide_index=True)
        st.download_button("⬇ Download filtered records (CSV)", data=filtered.to_csv(index=False).encode("utf-8"), file_name="homevalue_filtered_data.csv", mime="text/csv")
        if len(filtered) > 1000:
            st.caption("The on-screen table shows the first 1,000 matching rows; the CSV contains all matching rows.")
    with tab_charts:
        feature = st.selectbox("Choose a feature to inspect", FEATURE_COLUMNS, format_func=lambda x: FEATURE_LABELS[x])
        st.bar_chart(filtered[feature].value_counts(bins=24, sort=False).sort_index(), height=280)
        st.markdown("#### Feature relationship with median house value")
        st.scatter_chart(filtered.sample(min(2500, len(filtered)), random_state=42), x=feature, y="MedHouseVal", height=320) if not filtered.empty else st.caption("No records match the selected filters.")
    with tab_map:
        if not filtered.empty:
            st.map(filtered.sample(min(1500, len(filtered)), random_state=42), latitude="Latitude", longitude="Longitude")
            st.caption("Sampled neighbourhood coordinates from the California Housing dataset.")
        else:
            st.caption("No locations match the selected filters.")

elif page == "Model insights":
    st.markdown('<div class="section-head"><div><div class="eyebrow">MODEL LAB</div><h2>Performance & methodology</h2></div><div class="section-note">Held-out test split</div></div>', unsafe_allow_html=True)
    if metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE", f"${metrics['mae'] * 100000:,.0f}")
        m2.metric("RMSE", f"${metrics['rmse'] * 100000:,.0f}")
        m3.metric("R² score", f"{metrics['r2']:.4f}")
        m4.metric("Test samples", f"{metrics.get('test_rows', 0):,}")
        st.markdown("#### Metric interpretation")
        st.markdown(
            "- **MAE:** average absolute difference between predictions and observed target values, shown in USD.\n"
            "- **RMSE:** penalises larger errors more strongly than MAE.\n"
            "- **R²:** proportion of target variance explained by the baseline model on the held-out split."
        )
        with st.expander("View raw evaluation metrics"):
            st.json(metrics)
    st.markdown("#### Model pipeline")
    st.code("Input features → Median imputation → Linear Regression → House-value estimate", language="text")
    st.markdown("#### Feature correlation")
    st.bar_chart(data.corr(numeric_only=True)["MedHouseVal"].drop("MedHouseVal").sort_values(ascending=False), horizontal=True)
    st.warning("This is a baseline model. R² is not a percentage accuracy score, and the error metrics do not guarantee the quality of any individual estimate.")

else:
    st.markdown('<div class="section-head"><div><div class="eyebrow">PROJECT DETAILS</div><h2>About HomeValue</h2></div></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="soft-panel">
        <h3>🏡 End-to-end machine learning</h3>
        HomeValue demonstrates a reproducible supervised-learning workflow: data loading,
        validation, exploratory analysis, preprocessing, training, evaluation, persistence
        and an interactive application.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### Dataset features")
    st.dataframe(pd.DataFrame({"Feature": [FEATURE_LABELS[x] for x in FEATURE_COLUMNS], "Column": FEATURE_COLUMNS}), width="stretch", hide_index=True)
    st.markdown("#### Technology stack")
    st.markdown("Python · Pandas · NumPy · Scikit-learn · Joblib · Streamlit · Matplotlib · Seaborn · Pytest · GitHub Actions")
    st.markdown("#### Important limitations")
    st.warning("The California Housing data is historical, geographically limited and neighbourhood-level. It is not a current property-listing dataset. Do not use this educational model for mortgage, legal, tax, insurance, investment or professional appraisal decisions.")
    st.markdown("[View source code and documentation ↗](https://github.com/lingesh-130208/House-Price-Prediction)")

st.markdown(
    '<div class="footer">HOMEVALUE · MACHINE LEARNING DEMONSTRATION &nbsp; • &nbsp; California Housing dataset &nbsp; • &nbsp; Estimates are educational, not professional appraisals.</div>',
    unsafe_allow_html=True,
)
