
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/
wine_quality_model.pkl")

st.title("🍷 Wine Quality Prediction")
st.write("Predict wine quality using Machine Learning")

st.header("Enter Wine Details")

features = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol"
]

values = []

for feature in features:
    value = st.number_input(feature, value=0.0)
    values.append(value)

if st.button("Predict Wine Quality"):
    sample = pd.DataFrame([values], columns=features)
    prediction = model.predict(sample)
    st.success(f"Predicted Wine Quality: {prediction[0]}")

