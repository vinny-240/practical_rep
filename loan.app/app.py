
import streamlit as st
import os
import pickle
import pandas as pd

# Check application directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.write("Application directory:", BASE_DIR)
st.write("Files available:", os.listdir(BASE_DIR))

# Check model file
model_path = os.path.join(BASE_DIR, "loan_model.pkl")

st.write("Model file exists:", os.path.exists(model_path))

if os.path.exists(model_path):
    with open(model_path, "rb") as file:
        model = pickle.load(file)
    st.success("Model loaded successfully!")
else:
    st.error("loan_model.pkl is not found!")
