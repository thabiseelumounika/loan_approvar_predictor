
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Loan Predictor", layout="wide")

model = joblib.load("loan_model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")

st.title("🏦 Smart Loan Approval Predictor")

st.header("Applicant Details")

age = st.number_input("Age", min_value=18, max_value=60)

gender = st.selectbox("Gender",["Male","Female","Others"])

occupation = st.selectbox(
"Occupation",
["Engineer","Teacher","Student","Manager","Accountant",
"Architect","Receptionist","Banker","Writer","Chef","Others"]
)

education = st.selectbox(
"Education Level",
["High School","Associate's","Bachelor's","Master's","Others"]
)

marital = st.selectbox("Marital Status",["Single","Married"])

income_range = st.selectbox(
"Annual Income",
["Less than 2 Lakhs","2 – 5 Lakhs","5 – 10 Lakhs","10 – 20 Lakhs","Above 20 Lakhs"]
)

income_dict = {
"Less than 2 Lakhs":150000,
"2 – 5 Lakhs":350000,
"5 – 10 Lakhs":750000,
"10 – 20 Lakhs":1500000,
"Above 20 Lakhs":2500000
}

income = income_dict[income_range]

credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=700)

marks = None
if occupation == "Student":
    marks = st.slider("Student Marks (%)",0,100,75)

existing_loans = None
if occupation != "Student":
    existing_loans = st.selectbox("Existing Loans",["No","Yes"])

gender_map = {"Male":1,"Female":0,"Others":2}
gender_value = gender_map[gender]

occupation_dict = {
"Engineer":0,"Teacher":1,"Student":2,"Manager":3,
"Accountant":4,"Architect":5,"Receptionist":6,
"Banker":7,"Writer":8,"Chef":9,"Others":10
}

occupation_value = occupation_dict[occupation]

education_dict = {
"High School":0,
"Associate's":1,
"Bachelor's":2,
"Master's":3,
"Others":4
}

education_value = education_dict[education]

marital_value = 1 if marital=="Married" else 0

income_log = np.log1p(income)

if st.button("Predict Loan Status"):

    reason = ""

    if occupation == "Student":

        if marks < 75:
            st.error("❌ Loan Denied")
            reason = "Student marks are below 75%"
            probability = 0.25

        else:
            st.success("✅ Loan Approved")
            probability = 0.85

    else:

        denial_reasons = []
        if existing_loans == "Yes":
            denial_reasons.append("Applicant already has existing loans")
            probability = 0.30
        if credit_score < 650:
            denial_reasons.append("Credit score is also minimum")
            probability = 0.35
        if income < 200000:
            denial_reasons.append("Income below minimum requirement")
            probability = 0.40

        if len(denial_reasons) > 0:
            st.error("❌ Loan Denied")
            reason = " and ".join(denial_reasons)
        else:

            input_data = pd.DataFrame(
            [[age,gender_value,occupation_value,education_value,marital_value,income_log,credit_score]],
            columns=features
            )

            scaled_input = scaler.transform(input_data)

            prediction = model.predict(scaled_input)

            probability = model.predict_proba(scaled_input)[0][1]

            if prediction[0] == 1:
                st.success("✅ Loan Approved")
            elif income >= 300000 and existing_loans == "No":
                # Manual override rule to bypass strict ML Model for good profiles
                st.success("✅ Loan Approved")
                probability = 0.82  # Boost probability for display visually
            else:
                st.error("❌ Loan Denied")
                reason = "Model prediction indicates high risk"

    st.subheader("Approval Probability")
    st.progress(probability)
    st.write(f"Probability : {round(probability*100,2)} %")

    if reason != "":
        st.warning("Reason: " + reason)

