
import streamlit as st
import pandas as pd
import pickle

import os
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "loan_model.pkl")

with open(model_path, "rb") as file:
    model = pickle.load(file)

# Application Title
st.title("Loan Approval Prediction")
st.write("Enter Applicant Details to Predict Loan Status")

# Input Fields
income = st.number_input(
    "Applicant Income (₹'000/month)",
    min_value=0,
    value=45
)

credit = st.number_input(
    "Credit Score",
    min_value=0,
    value=750
)

loan = st.number_input(
    "Loan Amount (₹'000)",
    min_value=0,
    value=200
)

employment = st.number_input(
    "Employment Years",
    min_value=0,
    value=5
)

# Prediction Button
if st.button("Predict Loan Status"):

    # Create input DataFrame
    new_applicant = pd.DataFrame([{
        'Applicant Income': income,
        'Credit Score': credit,
        'Loan Amount': loan,
        'Employment Years': employment
    }])

    # Make Prediction
    prediction = model.predict(new_applicant)

    # Display Result
    if prediction[0] == 'Approved':
        st.success("Loan Status: APPROVED")
    else:
        st.error("Loan Status: REJECTED")
