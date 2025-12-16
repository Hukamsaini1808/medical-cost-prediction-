# Medical Cost Prediction

This project predicts the annual medical cost based on various patient features using machine learning models.

## Dataset

The dataset `medical_cost_prediction_dataset.csv` contains features like age, gender, BMI, smoker status, etc., and the target `annual_medical_cost`.

## Installation

1. Create a virtual environment: `python -m venv myenv`
2. Activate: `myenv\Scripts\activate` (Windows)
3. Install dependencies: `pip install -r requirements.txt`

## Training

Run `python src/train.py` to train models and save the best one (XGBoost) in `models/`.

## Running the App

Run `streamlit run app.py` to start the web app for predictions.

## Models Used

- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest
- XGBoost
- SVR
- KNN

Best model selected based on R2 score.