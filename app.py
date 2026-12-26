"""Streamlit application for house price estimation."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.data import FEATURE_COLUMNS, FEATURE_LABELS, load_housing_data
from src.model import load_model, save_metrics, save_model, train_and_evaluate
from src.paths import METRICS_PATH, MODEL_PATH

st.set_page_config(
    page_title="HomeValue | House Price Predictor",
    page_icon="🏡",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1180px;}
    .hero {padding: 1.6rem 1.8rem; border-radius: 18px;
           background: linear-gradient(120deg, #102b46, #1b5871);
           color: white; margin-bottom: 1.2rem;}
    .hero h1 {color: white; margin: 0; font-size: 2.2rem;}
    .hero p {color: #d9eaf2; margin: .45rem 0 0;}
    </style>
    <div class="hero">
      <h1>🏡 HomeValue</h1>
      <p>Explore neighbourhood data and estimate a house value using machine learning.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading California Housing dataset...")
def get_data() -> pd.DataFrame:
    return load_housing_data()


@st.cache_resource(show_spinner="Preparing prediction model...")
def get_model_and_metrics():
    if MODEL_PATH.exists():
        model = load_model(MODEL_PATH)
        metrics = (
            json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            if METRICS_PATH.exists()
            else None
        )
        return model, metrics

    model, metrics = train_and_evaluate(get_data())
    save_model(model, MODEL_PATH)
    save_metrics(metrics, METRICS_PATH)
    return model, metrics


try:
    data = get_data()
    model, metrics = get_model_and_metrics()
except Exception as exc:
    st.error(
        "The dataset or model could not be prepared. Check that the app has "
        "internet access for the first dataset download and that dependencies "
        "are installed."
    )
    st.exception(exc)
    st.stop()

st.caption("Dataset: California Housing · Algorithm: Linear Regression")
if metrics:
    metric_cols = st.columns(4)
    metric_cols[0].metric("Test MAE", f"${metrics['mae'] * 100000:,.0f}")
    metric_cols[1].metric("Test RMSE", f"${metrics['rmse'] * 100000:,.0f}")
    metric_cols[2].metric("Test R²", f"{metrics['r2']:.3f}")
    metric_cols[3].metric("Dataset rows", f"{metrics['dataset_rows']:,}")
    st.caption("Error metrics are converted from the dataset target unit (USD × 100,000).")

st.divider()
predict_tab, explore_tab, about_tab = st.tabs(
    ["💡 Predict a value", "📊 Explore the data", "ℹ️ About the project"]
)

with predict_tab:
    st.subheader("Neighbourhood details")
    st.write("Adjust the inputs below. Values start at the dataset medians.")

    defaults = data[FEATURE_COLUMNS].median()
    bounds = {
        "MedInc": (0, 20, 0.1),
        "HouseAge": (1, 52, 1),
        "AveRooms": (1, 20, 0.1),
        "AveBedrms": (0.1, 10, 0.1),
        "Population": (1, 40000, 10),
        "AveOccup": (1, 100, 0.1),
        "Latitude": (32, 42, 0.01),
        "Longitude": (-125, -114, 0.01),
    }

    with st.form("prediction_form"):
        input_cols = st.columns(2)
        values = {}
        for index, feature in enumerate(FEATURE_COLUMNS):
            low, high, step = bounds[feature]
            default = float(min(max(defaults[feature], low), high))
            values[feature] = input_cols[index % 2].number_input(
                FEATURE_LABELS[feature],
                min_value=float(low),
                max_value=float(high),
                value=default,
                step=float(step),
                key=f"input_{feature}",
            )
        submitted = st.form_submit_button(
            "Estimate house value",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        input_frame = pd.DataFrame([values], columns=FEATURE_COLUMNS)
        prediction = float(model.predict(input_frame)[0])
        predicted_usd = prediction * 100000
        st.success("Prediction generated successfully.")
        st.metric("Estimated median house value", f"${predicted_usd:,.0f}")
        st.caption(
            f"Model output: {prediction:.3f} × $100,000. "
            "This is an educational estimate, not a live market quote."
        )
        result = {**values, "predicted_value_usd": predicted_usd}
        st.download_button(
            "Download this prediction (CSV)",
            data=pd.DataFrame([result]).to_csv(index=False).encode("utf-8"),
            file_name="house_price_prediction.csv",
            mime="text/csv",
        )
        if prediction >= 5:
            st.warning(
                "This prediction is at the dataset's upper target cap. "
                "Interpret it cautiously."
            )

with explore_tab:
    st.subheader("Dataset snapshot")
    left, right = st.columns(2)
    left.metric("Rows", f"{len(data):,}")
    right.metric("Features", str(len(FEATURE_COLUMNS)))
    st.dataframe(data.describe().T.round(3), use_container_width=True)
    st.subheader("Feature correlation with target")
    correlations = data.corr(numeric_only=True)["MedHouseVal"].drop("MedHouseVal")
    st.bar_chart(correlations.sort_values())
    st.caption("Correlation indicates association, not causation.")
    st.download_button(
        "Download dataset (CSV)",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name="california_housing_dataset.csv",
        mime="text/csv",
    )

with about_tab:
    st.subheader("How the model works")
    st.markdown(
        """
        1. Load the California Housing dataset.
        2. Split the data into training and testing sets.
        3. Impute missing feature values using training-set medians.
        4. Fit a Linear Regression model.
        5. Evaluate predictions on held-out test data.
        """
    )
    st.write("Target unit: hundreds of thousands of US dollars.")
    st.warning(
        "This is historical neighbourhood-level census data, not individual "
        "live property listings or a professional property appraisal."
    )
    if metrics:
        st.subheader("Evaluation details")
        st.json(metrics)
