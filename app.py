# streamlit run app.py

import streamlit as st
import pandas as pd
import joblib

from preprocessing import clean_data


# -----------------------------------------
# Load the trained model
# -----------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("results/best_diabetes_model.joblib")


# -----------------------------------------
# Page setup
# -----------------------------------------

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Diabetes Prediction System")

st.write(
    "Enter the health measurements below to get a prediction "
    "from our trained machine learning model."
)

# Load model
try:
    model_bundle = load_model()

    model = model_bundle["model"]
    experiment = model_bundle["experiment"]
    model_name = model_bundle["model_name"]

    st.success(f"Model loaded: {model_name}")

except FileNotFoundError:
    st.error(
        "Trained model not found. Please run main.py first "
        "to train and save the model."
    )
    st.stop()


# -----------------------------------------
# User input
# -----------------------------------------

st.subheader("Enter Health Measurements")

pregnancies = st.number_input(
    "Number of Pregnancies",
    min_value=0,
    max_value=20,
    value=2
)

glucose = st.number_input(
    "Glucose Level (mg/dL)",
    min_value=0.0,
    max_value=300.0,
    value=120.0
)

blood_pressure = st.number_input(
    "Blood Pressure (mmHg)",
    min_value=0.0,
    max_value=200.0,
    value=70.0
)

skin_thickness = st.number_input(
    "Skin Thickness (mm)",
    min_value=0.0,
    max_value=100.0,
    value=20.0
)

insulin = st.number_input(
    "Insulin Level (mu U/mL)",
    min_value=0.0,
    max_value=1000.0,
    value=80.0
)

bmi = st.number_input(
    "BMI",
    min_value=0.0,
    max_value=80.0,
    value=25.0
)

diabetes_pedigree = st.number_input(
    "Diabetes Pedigree Function",
    min_value=0.0,
    max_value=3.0,
    value=0.5
)

age = st.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=30
)


# -----------------------------------------
# Prediction
# -----------------------------------------

if st.button("Predict", type="primary"):

    # Put user measurements into a DataFrame
    input_data = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": diabetes_pedigree,
        "Age": age
    }])

    # Apply the same cleaning approach used during training
    if experiment != "Original Data":
        input_data = clean_data(input_data)

    # Make prediction
    prediction = model.predict(input_data)[0]

    # Calculate probability
    probability = model.predict_proba(input_data)[0][1]

    st.divider()
    st.subheader("Prediction Results")

    if prediction == 1:
        st.warning("The model predicts: Likely diabetes")
    else:
        st.success("The model predicts: Diabetes not predicted")

    st.write(
        f"Estimated probability of the diabetes class: "
        f"**{probability * 100:.2f}%**"
    )

    st.progress(float(probability))

    st.caption(
        "This is a machine learning prediction, not a medical diagnosis. "
        "The probability is not a guarantee of whether someone has "
        "or will develop diabetes."
    )
