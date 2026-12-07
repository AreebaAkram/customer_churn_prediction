
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Allow imports from the src folder
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.config import THRESHOLD

MODEL_PATH = ROOT_DIR / "models" / "churn_lr_pipeline.joblib"


# Load model once and reuse it
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


final_lr = load_model()


# Default values calculated from X_train
DEFAULT_VALUES = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "TotalCharges": 1398.125
}


# Predict churn probability using all 19 input features
def predict_churn(row):
    input_df = pd.DataFrame([row])
    probability = final_lr.predict_proba(input_df)[0, 1]
    return probability


# ---------------- STREAMLIT INTERFACE ----------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("Customer Churn Prediction")
st.write(
    "Estimate the probability that a telecom customer will leave "
    "the service."
)

st.subheader("Customer Information")

with st.form("customer_form"):

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    tenure = st.slider(
        "Tenure (months)",
        min_value=0,
        max_value=72,
        value=12
    )

    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=200.0,
        value=70.0,
        step=1.0
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )

    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    submitted = st.form_submit_button("Predict Churn")


if submitted:

    # Start with typical training values
    customer = DEFAULT_VALUES.copy()

    # Replace the seven fields supplied by the user
    customer.update({
        "Contract": contract,
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "InternetService": internet_service,
        "PaymentMethod": payment_method,
        "TechSupport": tech_support,
        "OnlineSecurity": online_security
    })

    # TotalCharges is not user-entered.
    # At zero tenure, accumulated charges should be zero.
    if tenure == 0:
        customer["TotalCharges"] = 0.0

    probability = predict_churn(customer)

    st.subheader("Prediction Result")

    st.metric(
        "Churn Probability",
        f"{probability:.2%}"
    )

    if probability >= THRESHOLD:
        st.error("Flag for Retention Offer")
    else:
        st.success("No Retention Offer Recommended")

    st.write(
        f"Decision threshold: {THRESHOLD:.0%}"
    )

    st.caption(
        "The threshold is intentionally low because the assumed cost "
        "of missing a churner ($446.65) is much higher than the cost "
        "of unnecessarily flagging a stayer ($36.76)."
    )

    st.info(
        "Only 7 customer fields are available for testing purposes. The remaining fields use "
        "typical values from the training dataset (categorical modes "
        "and the median TotalCharges). TotalCharges is set to zero "
        "when tenure is zero."
    )
