import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

def load_data(filepath):
    df = pd.read_csv(filepath)
    return df

def preprocess_data(df):
    # Drop target from features
    X = df.drop('annual_medical_cost', axis=1)
    y = df['annual_medical_cost']
    
    # Identify categorical and numerical columns
    categorical_cols = ['gender', 'smoker', 'physical_activity_level', 'insurance_type', 'city_type']
    binary_cols = ['diabetes', 'hypertension', 'heart_disease', 'asthma']
    numerical_cols = ['age', 'bmi', 'daily_steps', 'sleep_hours', 'stress_level', 'doctor_visits_per_year', 'hospital_admissions', 'medication_count', 'insurance_coverage_pct', 'previous_year_cost']
    
    # Handle binary columns (already 0/1)
    # Encode categorical
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le
    
    # Scale numerical
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
    
    # Save preprocessors
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(label_encoders, 'models/label_encoders.pkl')
    
    return X, y, categorical_cols, numerical_cols, binary_cols

def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)