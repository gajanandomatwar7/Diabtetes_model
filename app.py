import numpy as np
import pandas as pd
import pickle
import streamlit as st
import os

# ============================================
# PAGE CONFIGURATION
# ============================================
st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

# ============================================
# LOAD SAVED PIPELINE (SINGLE PICKLE FILE)
# ============================================
@st.cache_resource
def load_pipeline():
    """
    Load the trained pipeline (scaler + model) from a single pickle file.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    saved_models_dir = os.path.join(base_dir, 'saved_models')
    
    pipeline_path = os.path.join(saved_models_dir, 'diabetes_pipeline.pkl')
    with open(pipeline_path, 'rb') as file:
        pipeline = pickle.load(file)
    
    return pipeline

# Load pipeline
try:
    pipeline = load_pipeline()
    model_loaded = True
except Exception as e:
    st.error(f"❌ Error loading pipeline: {e}")
    st.info("Please run the training script first to generate the pipeline file.")
    model_loaded = False

# ============================================
# APP TITLE AND DESCRIPTION
# ============================================
st.title("🩺 Diabetes Prediction App")
st.markdown("""
This app predicts whether a patient is **diabetic** or **not diabetic** 
based on medical diagnostic measurements.
""")

st.divider()

# ============================================
# INPUT FORM
# ============================================
st.subheader("📋 Patient Details")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input(
        'Pregnancies',
        min_value=0, max_value=20, value=1,
        help="Number of times pregnant"
    )
    
    glucose = st.number_input(
        'Glucose Level (mg/dL)',
        min_value=0, max_value=300, value=120,
        help="Plasma glucose concentration after 2 hours in an oral glucose tolerance test"
    )
    
    blood_pressure = st.number_input(
        'Blood Pressure (mm Hg)',
        min_value=0, max_value=200, value=70,
        help="Diastolic blood pressure"
    )
    
    skin_thickness = st.number_input(
        'Skin Thickness (mm)',
        min_value=0, max_value=100, value=20,
        help="Triceps skin fold thickness"
    )

with col2:
    insulin = st.number_input(
        'Insulin (μU/mL)',
        min_value=0, max_value=900, value=80,
        help="2-Hour serum insulin"
    )
    
    bmi = st.number_input(
        'BMI',
        min_value=0.0, max_value=70.0, value=25.0, step=0.1,
        help="Body mass index (weight in kg/(height in m)²)"
    )
    
    diabetes_pedigree = st.number_input(
        'Diabetes Pedigree Function',
        min_value=0.0, max_value=3.0, value=0.5, step=0.01,
        help="Diabetes pedigree function - scores likelihood of diabetes based on family history"
    )
    
    age = st.number_input(
        'Age (years)',
        min_value=0, max_value=120, value=30,
        help="Age in years"
    )

# ============================================
# PREDICTION BUTTON
# ============================================
st.divider()

if model_loaded:
    if st.button('🔍 Predict', type='primary', use_container_width=True):
        
        # Create DataFrame with proper column names (no warning!)
        input_data = pd.DataFrame([{
            'Pregnancies': pregnancies,
            'Glucose': glucose,
            'BloodPressure': blood_pressure,
            'SkinThickness': skin_thickness,
            'Insulin': insulin,
            'BMI': bmi,
            'DiabetesPedigreeFunction': diabetes_pedigree,
            'Age': age
        }])
        
        # Predict using pipeline (scaler + model handled automatically)
        prediction = pipeline.predict(input_data)
        
        # Display result
        st.divider()
        
        if prediction[0] == 0:
            st.success('## ✅ The person is **NOT DIABETIC**')
            st.balloons()
        else:
            st.error('## ⚠️ The person is **DIABETIC**')
            st.warning("Please consult a healthcare professional for proper diagnosis and treatment.")

# ============================================
# FOOTER
# ============================================
st.divider()
st.caption("""
💡 **Note:** This is a machine learning model for educational purposes. 
Always consult a qualified medical professional for actual diagnosis.
""")