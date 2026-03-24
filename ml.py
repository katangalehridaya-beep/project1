import pandas as pd
import os
import joblib
import json
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

print("🚀 Script Started")

df = pd.read_csv("diabetes.csv", header=None)

df.columns = [
    "Pregnancies","Glucose","BloodPressure","SkinThickness",
    "Insulin","BMI","DiabetesPedigreeFunction","Age","Outcome"
]

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

scaler = StandardScaler()
X = scaler.fit_transform(X)

model = LogisticRegression(max_iter=1000)
rfe = RFE(model, n_features_to_select=5)

X = rfe.fit_transform(X, y)

model.fit(X, y)

os.makedirs("model_artifacts", exist_ok=True)

joblib.dump(model, "model_artifacts/model.pkl")
joblib.dump(scaler, "model_artifacts/scaler.pkl")
joblib.dump(rfe, "model_artifacts/rfe.pkl")

print("✅ FINAL SUCCESS - MODEL READY")
