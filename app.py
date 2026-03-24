import streamlit as st
import numpy as np
import joblib
import json
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="🌱 GreenShift AI", layout="wide")

st.title("🌱 GreenShift AI — Smart Predictor")

# ================== LOAD FILES ==================
model = joblib.load("model_artifacts/model.pkl")
scaler = joblib.load("model_artifacts/scaler.pkl")
rfe = joblib.load("model_artifacts/rfe.pkl")

with open("model_artifacts/features.json") as f:
    feature_names = json.load(f)

with open("model_artifacts/metrics.json") as f:
    metrics = json.load(f)

# ================== INPUT ==================
st.sidebar.header("Enter Feature Values")

inputs = []
for feature in feature_names:
    val = st.sidebar.number_input(feature, value=0.0)
    inputs.append(val)

input_df = pd.DataFrame([inputs], columns=feature_names)

# ================== PROCESS ==================
scaled = scaler.transform(input_df)
final = rfe.transform(scaled)

# ================== PREDICT ==================
pred = model.predict(final)[0]
prob = model.predict_proba(final)[0]

st.subheader("Prediction")
st.metric("Predicted Class", int(pred))

# ================== PROBABILITY ==================
prob_df = pd.DataFrame({
    "Class": [f"Class {i}" for i in range(len(prob))],
    "Probability": prob
})

fig = px.bar(prob_df, x="Class", y="Probability", text="Probability", color="Class")
st.plotly_chart(fig)

# ================== METRICS ==================
st.subheader("Model Metrics")

col1, col2, col3 = st.columns(3)
col1.metric("Accuracy", f"{metrics['accuracy']:.2f}")
col2.metric("F1 Score", f"{metrics['f1']:.2f}")
col3.metric("ROC-AUC", f"{metrics['roc_auc']:.2f}")

st.success("✅ App Running Successfully!")
