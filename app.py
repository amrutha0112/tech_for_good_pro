# app.py
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("random_forest_osmi_model.joblib")

st.title("Workplace Mental Health Predictor")

st.write("""
This website predicts the likelihood that you currently have a mental health disorder 
based on your workplace conditions.
""")

def user_input():
    self_employed = st.selectbox("*Are you self-employed?*", ["Yes", "No"])
    company_size = st.selectbox(
        "How many employees does your company or organization have?",
        ["1-5", "6-25", "26-100", "100-500", "500-1000", "More than 1000", "Prefer not to say"]
    )
    tech_company = st.selectbox("Is your employer primarily a tech company/organization?", ["Yes", "No"])
    tech_role = st.selectbox("Is your primary role within your company related to tech/IT?", ["Yes", "No"])
    mental_health_benefits = st.selectbox(
        "Does your employer provide mental health benefits as part of healthcare coverage?",
        ["Yes", "No", "Don't know"]
    )
    know_options = st.selectbox(
        "Do you know the options for mental health care available under your employer-provided health coverage?",
        ["Yes", "No"]
    )
    employer_discussed = st.selectbox(
        "Has your employer ever formally discussed mental health (for example, as part of a wellness campaign or other official communication)?",
        ["Yes", "No"]
    )
    comfortable_supervisor = st.selectbox(
        "Would you feel comfortable discussing a mental health issue with your direct supervisor(s)?",
        ["Yes", "No"]
    )
    comfortable_coworkers = st.selectbox(
        "Would you feel comfortable discussing a mental health issue with your coworkers?",
        ["Yes", "No"]
    )

    # Create dataframe for model
    data = {
        "*Are you self-employed?*": self_employed,
        "How many employees does your company or organization have?": company_size,
        "Is your employer primarily a tech company/organization?": tech_company,
        "Is your primary role within your company related to tech/IT?": tech_role,
        "Does your employer provide mental health benefits as part of healthcare coverage?": mental_health_benefits,
        "Do you know the options for mental health care available under your employer-provided health coverage?": know_options,
        "Has your employer ever formally discussed mental health (for example, as part of a wellness campaign or other official communication)?": employer_discussed,
        "Would you feel comfortable discussing a mental health issue with your direct supervisor(s)?": comfortable_supervisor,
        "Would you feel comfortable discussing a mental health issue with your coworkers?": comfortable_coworkers
    }

    return pd.DataFrame([data])

# Get user input
input_df = user_input()

if st.button("Predict"):
    # Predict
    prediction = model.predict(input_df)[0]
    prediction_proba = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.error(f"High likelihood of having a mental health disorder (probability: {prediction_proba:.2f})")
        st.write("Consider seeking professional support or talking with HR/management.")
    else:
        st.success(f"Low likelihood of having a mental health disorder (probability: {prediction_proba:.2f})")
        st.write("Keep monitoring your well-being and don’t hesitate to ask for support if needed.")
