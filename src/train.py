import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
from preprocessing import load_data, preprocess_data, split_data

def train_models(X_train, y_train):
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(),
        'Lasso Regression': Lasso(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'XGBoost': XGBRegressor(objective='reg:squarederror', random_state=42),
        'SVR': SVR(),
        'KNN': KNeighborsRegressor()
    }
    
    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model
        print(f'{name} trained.')
    
    return trained_models

def evaluate_models(models, X_test, y_test):
    results = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        results[name] = {'MSE': mse, 'MAE': mae, 'R2': r2}
        print(f'{name}: MSE={mse:.2f}, MAE={mae:.2f}, R2={r2:.2f}')
    
    return results

def save_best_model(models, results):
    best_model_name = max(results, key=lambda x: results[x]['R2'])
    best_model = models[best_model_name]
    joblib.dump(best_model, f'models/{best_model_name.replace(" ", "_").lower()}.pkl')
    print(f'Best model {best_model_name} saved.')
    return best_model_name

if __name__ == '__main__':
    df = load_data('medical_cost_prediction_dataset.csv')
    X, y, cat_cols, num_cols, bin_cols = preprocess_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    models = train_models(X_train, y_train)
    results = evaluate_models(models, X_test, y_test)
    best = save_best_model(models, results)