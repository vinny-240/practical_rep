import streamlit as st
import pandas as pd
import joblib
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'customer_spending_model.pkl')
model = joblib.load(model_path)
scaler = model['scaler']
knn = model['knn']
st.set_page_config(page_title="Customer Spending Prediction",page_icon="🛍️",layout="centered")
st.title("🛍️ Customer Spending Category Prediction")
st.write("Predict customer spending categories using KNN Classification.")
st.divider()
st.subheader("Enter Customer Details")
income = st.number_input("Annual Income (₹ Lakhs)",min_value=0.0,max_value=1000.0,value=6.0)
score = st.number_input("Spending Score",min_value=0.0,max_value=100.0,value=45.0)
if st.button("Predict Category"):
    new_customer = pd.DataFrame({'Annual Income': [income],'Spending Score': [score]})
    scaled_data = scaler.transform(new_customer)
    prediction = knn.predict(scaled_data)
    st.success(f"Predicted Spending Category: {prediction[0]}")
    if prediction[0] == "Low":
        st.info("This customer belongs to the Low Spending Category.")
    elif prediction[0] == "Medium":
        st.info("This customer belongs to the Medium Spending Category.")
    else:
        st.info("This customer belongs to the High Spending Category.")

st.divider()

st.caption("Machine Learning Model: K-Nearest Neighbors (KNN)")
