import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# Load trained pipeline
pipeline = joblib.load("model_pipeline.pkl")

# Load dataset
df = pd.read_csv(r"Database\creditcard.csv")
X = df.drop("Class", axis=1)
y = df["Class"]

# App title
st.title("💳 Credit Card Fraud Detection System")
st.write("AI model predicts whether a transaction is fraud or normal.")

# Random transaction prediction
if st.button("Test Random Transaction"):

    sample = X.sample(1)
    prediction = pipeline.predict(sample)[0]
    prob = pipeline.predict_proba(sample)[0][1]

    st.subheader("Transaction Details")
    st.dataframe(sample)

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"🚨 Fraud Detected (Probability: {prob:.2f})")
    else:
        st.success(f"✅ Normal Transaction (Fraud Probability: {prob:.2f})")

# Dataset overview

st.subheader("Dataset Overview")

fraud_count = y.sum()
normal_count = len(y) - fraud_count

st.write("Normal transactions:", normal_count)
st.write("Fraud transactions:", fraud_count)

# Model performance metrics
st.subheader("Model Performance")

y_pred = pipeline.predict(X)

acc = accuracy_score(y, y_pred)
prec = precision_score(y, y_pred)
rec = recall_score(y, y_pred)
f1 = f1_score(y, y_pred)

st.write(f"Accuracy: {acc:.4f}")
st.write(f"Precision: {prec:.4f}")
st.write(f"Recall: {rec:.4f}")
st.write(f"F1 Score: {f1:.4f}")
