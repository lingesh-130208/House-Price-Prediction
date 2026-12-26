"""Streamlit application for house price estimation."""
import json
import pandas as pd
import streamlit as st
from src.data import FEATURE_COLUMNS,FEATURE_LABELS,load_housing_data
from src.model import load_model,train_and_evaluate,save_metrics,save_model
from src.paths import METRICS_PATH,MODEL_PATH
st.set_page_config(page_title="HomeValue | House Price Predictor",page_icon="🏡",layout="wide")
st.markdown('''<style>.block-container{padding-top:2rem;max-width:1180px}.hero{padding:1.5rem 1.7rem;border-radius:18px;background:linear-gradient(120deg,#102b46,#1b5871);color:white;margin-bottom:1.2rem}.hero h1{color:white;margin:0;font-size:2.2rem}.hero p{color:#d9eaf2;margin:.45rem 0 0}</style><div class="hero"><h1>🏡 HomeValue</h1><p>Explore neighbourhood features and estimate a house value with Linear Regression.</p></div>''',unsafe_allow_html=True)
@st.cache_data(show_spinner="Loading housing dataset...")
def get_data(): return load_housing_data()
@st.cache_resource(show_spinner="Preparing model...")
def get_model_and_metrics():
    if MODEL_PATH.exists():
        model=load_model(MODEL_PATH); metrics=json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else None; return model,metrics
    model,metrics=train_and_evaluate(get_data()); save_model(model,MODEL_PATH); save_metrics(metrics,METRICS_PATH); return model,metrics
try:
    data=get_data(); model,metrics=get_model_and_metrics()
except Exception as exc:
    st.error("Dataset/model preparation failed. Check internet connectivity and dependencies."); st.exception(exc); st.stop()
st.caption("Dataset: California Housing · Algorithm: Linear Regression")
if metrics:
    c1,c2,c3,c4=st.columns(4); c1.metric("Test MAE",f"{metrics['mae']:.3f}"); c2.metric("Test RMSE",f"{metrics['rmse']:.3f}"); c3.metric("Test R²",f"{metrics['r2']:.3f}"); c4.metric("Dataset rows",f"{metrics['dataset_rows']:,}")
st.divider(); predict_tab,explore_tab,about_tab=st.tabs(["💡 Predict a value","📊 Explore the data","ℹ️ About"])
with predict_tab:
    st.subheader("Neighbourhood details"); st.write("Adjust inputs below. Defaults use dataset medians."); defaults=data[FEATURE_COLUMNS].median()
    bounds={"MedInc":(0,20,.1),"HouseAge":(1,52,1),"AveRooms":(1,20,.1),"AveBedrms":(.1,10,.1),"Population":(1,40000,10),"AveOccup":(1,100,.1),"Latitude":(32,42,.01),"Longitude":(-125,-114,.01)}
    with st.form("prediction_form"):
        cols=st.columns(2); values={}
        for i,feature in enumerate(FEATURE_COLUMNS):
            low,high,step=bounds[feature]; values[feature]=cols[i%2].number_input(FEATURE_LABELS[feature],min_value=float(low),max_value=float(high),value=float(min(max(defaults[feature],low),high)),step=float(step),key=f"input_{feature}")
        submitted=st.form_submit_button("Estimate house value",type="primary",use_container_width=True)
    if submitted:
        prediction=float(model.predict(pd.DataFrame([values],columns=FEATURE_COLUMNS))[0]); st.success("Prediction generated."); st.metric("Estimated median house value",f"${prediction*100000:,.0f}"); st.caption(f"Raw output: {prediction:.3f} × $100,000. Not a live market quote.")
        if prediction>=5: st.warning("Prediction is at the dataset's upper target cap; interpret cautiously.")
with explore_tab:
    st.subheader("Dataset snapshot"); left,right=st.columns(2); left.metric("Rows",f"{len(data):,}"); right.metric("Features",str(len(FEATURE_COLUMNS))); st.dataframe(data.describe().T.round(3),use_container_width=True); st.subheader("Feature correlation with target"); st.bar_chart(data.corr(numeric_only=True)["MedHouseVal"].drop("MedHouseVal").sort_values()); st.caption("Correlation is association, not causation.")
with about_tab:
    st.subheader("Model workflow"); st.markdown("1. Load California Housing data.\n2. Split train/test rows.\n3. Impute missing input values with training medians.\n4. Fit Linear Regression.\n5. Evaluate on held-out data."); st.write("Target unit: $100,000; app converts to USD."); st.warning("Historical neighbourhood-level census data, not individual live property listings or a professional appraisal.");
    if metrics: st.json(metrics)
