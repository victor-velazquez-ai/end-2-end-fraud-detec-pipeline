
import streamlit as st
import pandas as pd
from src.models.predict import predict

st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")

st.title("🛡️ Fraud Detection Dashboard")
st.markdown("Upload a CSV or enter a single transaction to get predictions.")

with st.expander("Upload CSV"):
    file = st.file_uploader("CSV with transactions", type=["csv"]
                             , help="Columns must match the model schema.")
    if file is not None:
        df = pd.read_csv(file)
        yhat, proba, anom = predict(df)
        out = df.copy()
        out["probability"] = proba
        out["prediction"] = yhat
        out["anomaly_score"] = anom
        st.dataframe(out.head(50))
        st.download_button("Download predictions", out.to_csv(index=False).encode("utf-8"),
                           file_name="predictions.csv" )

st.divider()
st.subheader("Single Transaction")

col1, col2, col3 = st.columns(3)

with col1:
    amount = st.number_input("amount", min_value=0.0, value=127.5)
    time_since_last_tx = st.number_input("time_since_last_tx (sec)", min_value=0.0, value=3600.0)
    merchant_category = st.selectbox("merchant_category", ["groceries","gas","electronics","fashion","restaurants","travel"])
    country = st.selectbox("country", ["US","MX","CA","GB","DE","FR","IN","BR"])

with col2:
    user_age = st.number_input("user_age", min_value=0, max_value=120, value=34)
    device_type = st.selectbox("device_type", ["mobile","desktop"])
    num_prev_frauds = st.number_input("num_prev_frauds", min_value=0, step=1, value=0)
    chargeback_ratio = st.slider("chargeback_ratio", min_value=0.0, max_value=1.0, value=0.02)

with col3:
    is_international = st.selectbox("is_international", [0,1], index=0)
    tx_hour = st.slider("tx_hour", 0, 23, 14)
    tx_dayofweek = st.slider("tx_dayofweek", 0, 6, 2)

if st.button("Predict"):
    row = {
        "amount": amount,
        "time_since_last_tx": time_since_last_tx,
        "merchant_category": merchant_category,
        "country": country,
        "user_age": user_age,
        "device_type": device_type,
        "num_prev_frauds": num_prev_frauds,
        "chargeback_ratio": chargeback_ratio,
        "is_international": int(is_international),
        "tx_hour": int(tx_hour),
        "tx_dayofweek": int(tx_dayofweek),
    }
    df = pd.DataFrame([row])
    yhat, proba, anom = predict(df)
    st.success(f"Prediction: {int(yhat[0])} | Probability: {proba[0]:.3f} | Anomaly score: {anom[0]:.3f}")
