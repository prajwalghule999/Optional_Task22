import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Loan Approval Prediction System")
st.markdown("Enter the applicant details to predict whether the loan will be approved.")

@st.cache_resource
def load_models():
    model = joblib.load("./models/loan_model.pkl")
    scaler = joblib.load("./models/loan_scaler.pkl")
    columns = joblib.load("./models/loan_columns.pkl")
    return model, scaler, columns

model, scaler, columns = load_models()

gender = st.selectbox("Gender", ["Male", "Female"])

married = st.selectbox("Married", ["Yes", "No"])

dependents = st.selectbox(
    "Dependents",
    ["0", "1", "2", "3+"]
)

education = st.selectbox(
    "Education",
    ["Graduate", "Not Graduate"]
)

self_employed = st.selectbox(
    "Self Employed",
    ["No", "Yes"]
)

applicant_income = st.number_input(
    "Applicant Income",
    min_value=0,
    value=5000
)

coapplicant_income = st.number_input(
    "Coapplicant Income",
    min_value=0.0,
    value=0.0
)

loan_amount = st.number_input(
    "Loan Amount",
    min_value=1.0,
    value=120.0
)

loan_term = st.number_input(
    "Loan Amount Term (Months)",
    min_value=12.0,
    value=360.0
)

credit_history = st.selectbox(
    "Credit History",
    [1.0, 0.0]
)

property_area = st.selectbox(
    "Property Area",
    ["Urban", "Semiurban", "Rural"]
)

if st.button("Predict Loan Status"):

    input_df = pd.DataFrame({
        "Gender": [gender],
        "Married": [married],
        "Dependents": [dependents],
        "Education": [education],
        "Self_Employed": [self_employed],
        "ApplicantIncome": [applicant_income],
        "CoapplicantIncome": [coapplicant_income],
        "LoanAmount": [loan_amount],
        "Loan_Amount_Term": [loan_term],
        "Credit_History": [credit_history],
        "Property_Area": [property_area]
    })

    input_df = pd.get_dummies(input_df)

    input_df = input_df.reindex(
        columns=columns,
        fill_value=0
    )

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]

    probability = model.predict_proba(input_scaled)[0]

    st.markdown("---")

    if prediction == 1:
        st.success("✅ Loan Approved")
        st.write(f"**Confidence:** {probability[1]*100:.2f}%")
    else:
        st.error("❌ Loan Rejected")
        st.write(f"**Confidence:** {probability[0]*100:.2f}%")

    st.markdown("---")

    st.subheader("Applicant Details")

    st.dataframe(input_df)