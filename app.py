import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="UPI Fraud Detector", page_icon="🔍")
st.title("🔍 UPI Fraud Detection System")
st.write("Enter transaction details to check the fraud risk.")

model = joblib.load("fraud_model.pkl")

t_type = st.selectbox("Transaction type", ["TRANSFER", "CASH_OUT"])
amount = st.number_input("Amount (₹)", min_value=0.0, value=1000.0)
old_orig = st.number_input("Sender balance before", min_value=0.0, value=5000.0)
new_orig = st.number_input("Sender balance after", min_value=0.0, value=4000.0)
old_dest = st.number_input("Receiver balance before", min_value=0.0, value=0.0)
new_dest = st.number_input("Receiver balance after", min_value=0.0, value=1000.0)
hour = st.slider("Hour of day", 0, 23, 12)

if st.button("Check Transaction"):
    row = pd.DataFrame([{
        "type": 0 if t_type == "TRANSFER" else 1,
        "amount": amount,
        "oldbalanceOrg": old_orig,
        "newbalanceOrig": new_orig,
        "oldbalanceDest": old_dest,
        "newbalanceDest": new_dest,
        "hour": hour,
        "errorOrig": new_orig + amount - old_orig,
        "errorDest": old_dest + amount - new_dest,
    }])
    prob = float(model.predict_proba(row)[0][1])
    st.metric("Fraud risk score", f"{prob*100:.1f}%")
    st.progress(min(prob, 1.0))
    if prob > 0.5:
        st.error("⚠️ Suspicious transaction")
    else:
        st.success("✅ Looks safe")

st.caption("Model trained on the PaySim synthetic financial dataset.")