import streamlit as st
import pandas as pd
import joblib

model = joblib.load("stacking_classifier.pkl")

st.title("Breast Cancer Prediction using Stacking Classifier")

mean_radius = st.number_input("Mean Radius")
mean_texture = st.number_input("Mean Texture")
mean_perimeter = st.number_input("Mean Perimeter")
mean_area = st.number_input("Mean Area")
mean_smoothness = st.number_input("Mean Smoothness")

if st.button("Predict"):

    data = pd.DataFrame(
        [[
            mean_radius,
            mean_texture,
            mean_perimeter,
            mean_area,
            mean_smoothness
        ]],
        columns=[
            'mean radius',
            'mean texture',
            'mean perimeter',
            'mean area',
            'mean smoothness'
        ]
    )

    st.warning(
        "This demo uses only 5 features. "
        "For full accuracy use all 30 features."
    )