# python -m streamlit run app.py

import streamlit as st
import pandas as pd
import joblib
import os

from preprocessing import clean_data


# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)


# --------------------------------------------------
# 2. Load the saved model
# --------------------------------------------------

@st.cache_resource
def load_model():

    model_path = "results/best_diabetes_model.joblib"

    if not os.path.exists(model_path):
        return None

    model_bundle = joblib.load(model_path)

    return model_bundle


model_bundle = load_model()


# --------------------------------------------------
# 3. Application title
# --------------------------------------------------

st.title("Diabetes Prediction System")

st.write(
    "Enter the health measurements below to receive "
    "a prediction from the trained machine learning model."
)

st.info(
    "This application is for educational purposes only. "
    "It does not provide a medical diagnosis."
)


# --------------------------------------------------
# 4. Check whether a trained model exists
# --------------------------------------------------

if model_bundle is None:

    st.error(
        "No trained model was found. "
        "Please run main.py first."
    )

    st.stop()


# Get the complete pipeline
model = model_bundle["model"]

experiment = model_bundle["experiment"]
model_name = model_bundle["model_name"]

st.write("DEBUG - Model type:", type(model))
st.write("DEBUG - Experiment:", experiment)
st.write("DEBUG - Pipeline steps:", list(model.named_steps.keys()))

classifier = model.named_steps["classifier"]

st.write(
    "DEBUG - Classifier expects features:",
    classifier.n_features_in_
)

if "feature_selection" in model.named_steps:

    selector = model.named_steps["feature_selection"]

    st.write(
        "DEBUG - Feature selector expects:",
        selector.n_features_in_
    )

    st.write(
        "DEBUG - Selected features:",
        selector.get_support()
    )



# --------------------------------------------------
# 5. Verify that the complete pipeline was loaded
# --------------------------------------------------

if not hasattr(model, "named_steps"):

    st.error(
        "The saved model is not a complete pipeline. "
        "Please retrain the model by running main.py."
    )

    st.stop()


st.write(
    "**Pipeline steps:**",
    list(model.named_steps.keys())
)


# --------------------------------------------------
# 6. Input fields
# --------------------------------------------------

st.subheader("Enter Health Measurements")

col1, col2 = st.columns(2)

with col1:

    pregnancies = st.number_input(
        "Pregnancies",
        min_value=0,
        max_value=20,
        value=0,
        step=1
    )

    glucose = st.number_input(
        "Glucose",
        min_value=0.0,
        max_value=300.0,
        value=120.0
    )

    blood_pressure = st.number_input(
        "Blood Pressure",
        min_value=0.0,
        max_value=200.0,
        value=70.0
    )

    skin_thickness = st.number_input(
        "Skin Thickness",
        min_value=0.0,
        max_value=100.0,
        value=20.0
    )


with col2:

    insulin = st.number_input(
        "Insulin",
        min_value=0.0,
        max_value=1000.0,
        value=80.0
    )

    bmi = st.number_input(
        "BMI",
        min_value=0.0,
        max_value=100.0,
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
        value=30,
        step=1
    )


# --------------------------------------------------
# 7. Make a prediction
# --------------------------------------------------

if st.button("Predict", type="primary", use_container_width=True):

    # Create input DataFrame with all 8 features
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

    # Apply the same zero-value cleaning used during training
    if experiment != "Original Data":

        input_data = clean_data(input_data)

    try:

        # Predict using the COMPLETE pipeline
        prediction = model.predict(input_data)[0]

        # Get probability for class 1
        probabilities = model.predict_proba(input_data)[0]

        positive_class_index = list(model.classes_).index(1)

        probability = probabilities[positive_class_index]

        # Display results
        st.subheader("Prediction Result")

        if prediction == 1:

            st.error(
                "The model predicts a positive diabetes result."
            )

        else:

            st.success(
                "The model predicts a negative diabetes result."
            )

        st.write(
            f"**Estimated probability of a positive result:** "
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))

        st.caption(
            "This percentage is the model's estimated probability "
            "for the positive class, not a diagnosis or a guarantee."
        )

    except Exception as error:

        st.error("An error occurred while making the prediction.")

        st.code(str(error))
