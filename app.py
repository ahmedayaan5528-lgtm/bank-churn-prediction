import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="Bank Churn Predictor", page_icon="🏦", layout="wide")

MODEL_PATH = Path(__file__).with_name("churn_model.joblib")
REQUIRED_COLUMNS = [
    "CreditScore", "Geography", "Gender", "Age", "Tenure",
    "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember",
    "EstimatedSalary",
]

@st.cache_resource
def load_artifact(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path.name}. Run the notebook's final model-saving cell "
            "and place churn_model.joblib beside app.py."
        )
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "pipeline" not in artifact or "threshold" not in artifact:
        raise ValueError("The model file must contain the notebook's 'pipeline' and 'threshold' keys.")
    return artifact["pipeline"], float(artifact["threshold"])

try:
    model, threshold = load_artifact(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.stop()

st.title("🏦 Bank Customer Churn Prediction")
st.write(
    "Estimate the probability that a customer will leave the bank. "
    "The prediction uses the trained preprocessing + XGBoost pipeline from the notebook."
)
st.caption(f"Decision threshold saved by the notebook: {threshold:.3f}")

tab_single, tab_batch = st.tabs(["Single customer", "Batch CSV prediction"])

with tab_single:
    st.subheader("Enter customer details")
    with st.form("customer_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            credit_score = st.number_input("Credit score", min_value=300, max_value=900, value=650, step=1)
            geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
            gender = st.selectbox("Gender", ["Female", "Male"])
            age = st.number_input("Age", min_value=18, max_value=100, value=40, step=1)
        with c2:
            tenure = st.number_input("Tenure (years)", min_value=0, max_value=10, value=5, step=1)
            balance = st.number_input("Account balance", min_value=0.0, value=75000.0, step=1000.0)
            products = st.number_input("Number of products", min_value=1, max_value=4, value=2, step=1)
        with c3:
            has_card = st.selectbox("Has credit card?", ["Yes", "No"])
            active = st.selectbox("Is active member?", ["Yes", "No"])
            salary = st.number_input("Estimated salary", min_value=0.0, value=100000.0, step=1000.0)
        submitted = st.form_submit_button("Predict churn", type="primary")

    if submitted:
        customer = pd.DataFrame([{
            "CreditScore": credit_score,
            "Geography": geography,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": products,
            "HasCrCard": 1 if has_card == "Yes" else 0,
            "IsActiveMember": 1 if active == "Yes" else 0,
            "EstimatedSalary": salary,
        }], columns=REQUIRED_COLUMNS)
        probability = float(model.predict_proba(customer)[:, 1][0])
        prediction = int(probability >= threshold)
        left, right = st.columns(2)
        left.metric("Estimated churn probability", f"{probability:.1%}")
        right.metric("Model decision", "Likely to churn" if prediction else "Less likely to churn")
        st.progress(min(max(probability, 0.0), 1.0))
        if prediction:
            st.warning("This customer is above the model's saved decision threshold.")
        else:
            st.success("This customer is below the model's saved decision threshold.")
        st.caption("This is a model estimate, not a guarantee or a decision to take action.")

with tab_batch:
    st.subheader("Upload customer data")
    st.write("Upload a CSV containing these exact input columns:")
    st.code(", ".join(REQUIRED_COLUMNS))
    uploaded = st.file_uploader("Choose a customer CSV", type=["csv"], key="batch_csv")
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            missing = [col for col in REQUIRED_COLUMNS if col not in data.columns]
            if missing:
                st.error("Missing required columns: " + ", ".join(missing))
            elif data.empty:
                st.warning("The uploaded CSV has no rows.")
            else:
                X = data[REQUIRED_COLUMNS].copy()
                probabilities = model.predict_proba(X)[:, 1]
                results = data.copy()
                results["churn_probability"] = probabilities
                results["churn_prediction"] = np.where(probabilities >= threshold, 1, 0)
                results["churn_label"] = np.where(
                    probabilities >= threshold, "Likely to churn", "Less likely to churn"
                )
                st.success(f"Scored {len(results):,} customers.")
                st.dataframe(
                    results.sort_values("churn_probability", ascending=False),
                    use_container_width=True,
                )
                st.download_button(
                    "Download predictions CSV",
                    data=results.to_csv(index=False).encode("utf-8"),
                    file_name="bank_churn_predictions.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Could not process this CSV: {exc}")

st.divider()
st.caption(
    "Model artifact: churn_model.joblib · Inputs and feature engineering must match "
    "the training notebook. Do not upload customer data you are not authorized to process."
)
