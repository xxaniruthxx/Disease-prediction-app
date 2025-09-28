# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# ----------------------
# Helper function: preprocess dataset
# ----------------------
def preprocess(df):
    # Fill missing numeric values with mean
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(df[col].mean())

    # Encode categorical columns
    for col in df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

    # Separate features and target (last column)
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # Ensure target is integer (for classification)
    if pd.api.types.is_float_dtype(y) or pd.api.types.is_numeric_dtype(y):
        y = y.astype(int)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y, scaler

# ----------------------
# Load datasets
# ----------------------
kidney_df = pd.read_csv("kidney.csv")
liver_df = pd.read_csv("liver.csv")
parkinsons_df = pd.read_csv("parkinsons.csv")

# ----------------------
# Preprocess datasets
# ----------------------
kidney_X, kidney_y, kidney_scaler = preprocess(kidney_df)
liver_X, liver_y, liver_scaler = preprocess(liver_df)
parkinsons_X, parkinsons_y, parkinsons_scaler = preprocess(parkinsons_df)

# ----------------------
# Train Random Forest Models (with stratify)
# ----------------------
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
    }
    # ROC-AUC only if more than 1 class present
    if len(np.unique(y_test)) > 1:
        metrics["ROC-AUC"] = roc_auc_score(y_test, model.predict_proba(X_test)[:,1])
    else:
        metrics["ROC-AUC"] = "N/A"
    return model, metrics

kidney_model, kidney_metrics = train_model(kidney_X, kidney_y)
liver_model, liver_metrics = train_model(liver_X, liver_y)
parkinsons_model, parkinsons_metrics = train_model(parkinsons_X, parkinsons_y)

# ----------------------
# Streamlit App
# ----------------------
st.title("🩺 Multi-Disease Prediction System")

st.header("Model Performance")
st.subheader("Kidney Disease")
st.write(kidney_metrics)
st.subheader("Liver Disease")
st.write(liver_metrics)
st.subheader("Parkinson's Disease")
st.write(parkinsons_metrics)

st.sidebar.header("Enter Patient Data for Prediction")

# ----------------------
# User input function
# ----------------------
def user_input(df):
    data = {}
    for col in df.columns[:-1]:
        min_val = float(df[col].min())
        max_val = float(df[col].max())
        mean_val = float(df[col].mean())
        data[col] = st.sidebar.slider(col, min_value=min_val, max_value=max_val, value=mean_val)
    return pd.DataFrame([data])

# ----------------------
# Get user inputs
# ----------------------
kidney_input = user_input(kidney_df)
liver_input = user_input(liver_df)
parkinsons_input = user_input(parkinsons_df)

# Scale inputs
kidney_scaled = kidney_scaler.transform(kidney_input)
liver_scaled = liver_scaler.transform(liver_input)
parkinsons_scaled = parkinsons_scaler.transform(parkinsons_input)

# ----------------------
# Predict probabilities safely
# ----------------------
def get_prob(model, scaled_input):
    probs = model.predict_proba(scaled_input)
    if probs.shape[1] == 1:
        # Single class model
        return 0.0 if model.classes_[0] == 0 else 1.0
    else:
        return probs[0][1]

kidney_prob = get_prob(kidney_model, kidney_scaled)
liver_prob = get_prob(liver_model, liver_scaled)
parkinsons_prob = get_prob(parkinsons_model, parkinsons_scaled)

# ----------------------
# Show predictions
# ----------------------
st.header("Predicted Disease Risk (%)")
st.write(f"**Kidney Disease Risk:** {kidney_prob*100:.2f}%")
st.write(f"**Liver Disease Risk:** {liver_prob*100:.2f}%")
st.write(f"**Parkinson's Disease Risk:** {parkinsons_prob*100:.2f}%")
