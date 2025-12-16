import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model and preprocessors
model = joblib.load('models/xgboost.pkl')  # Assuming XGBoost is best, or load dynamically
scaler = joblib.load('models/scaler.pkl')
label_encoders = joblib.load('models/label_encoders.pkl')

# Feature names
features = ['age', 'gender', 'bmi', 'smoker', 'diabetes', 'hypertension', 'heart_disease', 'asthma', 
            'physical_activity_level', 'daily_steps', 'sleep_hours', 'stress_level', 
            'doctor_visits_per_year', 'hospital_admissions', 'medication_count', 
            'insurance_type', 'insurance_coverage_pct', 'city_type', 'previous_year_cost']

numerical_cols = ['age', 'bmi', 'daily_steps', 'sleep_hours', 'stress_level', 'doctor_visits_per_year', 'hospital_admissions', 'medication_count', 'insurance_coverage_pct', 'previous_year_cost']
binary_cols = ['diabetes', 'hypertension', 'heart_disease', 'asthma']
categorical_cols = ['gender', 'smoker', 'physical_activity_level', 'insurance_type', 'city_type']

st.title('Medical Cost Prediction')

st.write('Enter the patient details to predict annual medical cost.')

inputs = {}
for col in features:
    if col in numerical_cols:
        inputs[col] = st.number_input(col, value=0.0 if col != 'age' else 30)
    elif col in binary_cols:
        inputs[col] = st.selectbox(col, [0, 1])
    elif col == 'gender':
        inputs[col] = st.selectbox(col, ['Male', 'Female'])
    elif col == 'smoker':
        inputs[col] = st.selectbox(col, ['Yes', 'No'])
    elif col == 'physical_activity_level':
        inputs[col] = st.selectbox(col, ['Low', 'Medium', 'High'])
    elif col == 'insurance_type':
        inputs[col] = st.selectbox(col, ['Private', 'Government', 'None'])
    elif col == 'city_type':
        inputs[col] = st.selectbox(col, ['Urban', 'Semi-Urban', 'Rural'])

if st.button('Predict'):
    # Preprocess
    input_df = pd.DataFrame([inputs])
    
    # Encode categoricals
    for col in categorical_cols:
        input_df[col] = label_encoders[col].transform(input_df[col])
    
    # Scale numerical
    input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])
    
    # Predict
    prediction = model.predict(input_df)[0]
    st.write(f'Predicted Annual Medical Cost: ${prediction:.2f}')