# This app.py code is to be pasted in Git hub
# - ** not to run here

import streamlit as st
import pandas as pd
import joblib

# Load the saved ML model
model = joblib.load('student_pass_model.pkl')

# Application title
st.title("Student Pass/Fail Prediction")

st.write("Enter student details below:")

# Get inputs from the user
study_hours = st.number_input(
    "Study Hours Per Day",
    min_value=0.0,
    max_value=24.0,
    value=5.0
)

attendance = st.number_input(
    "Attendance Percentage",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

# Prediction button
if st.button("Predict Result"):

    input_data = pd.DataFrame({
        'Study_Hours': [study_hours],
        'Attendance': [attendance]
    })

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    if prediction == 1:
        st.success("Prediction: PASS")
    else:
        st.error("Prediction: FAIL")

    st.write(
        "Estimated probability of passing:",
        f"{probability[1] * 100:.2f}%"
    )
