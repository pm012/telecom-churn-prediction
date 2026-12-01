"""Save holdout probabilities of ALL trained models for the Streamlit app.

Run once from the project root (after training):
    python -m src.export_holdout_predictions

Uses exactly the same stratified split as model_evaluation.py
(test_size=0.2, random_state=42), so the numbers match model_results.csv.
"""
import os

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

try:
    from .data_preprocessing import DataPreprocessor
except ImportError:
    from data_preprocessing import DataPreprocessor

MODELS_DIR = 'models'
OUTPUT_PATH = os.path.join(MODELS_DIR, 'holdout_predictions.csv')

# Keep in sync with MODEL_NAME_MAP in app/core/model_manager.py
MODEL_NAME_MAP = {
    'logistic_regression_model': 'Logistic Regression',
    'random_forest_model': 'Random Forest',
    'gradient_boosting_model': 'Gradient Boosting',
    'xgboost_model': 'XGBoost',
    'lightgbm_model': 'LightGBM',
    'decision_tree_model': 'Decision Tree',
    'knn_model': 'KNN',
}


def main():
    data = pd.read_csv('data/raw/internet_service_churn.csv',
                       na_values=['', ' ', 'NA', 'null', 'NULL'])
    target = data['churn'].copy()
    features = data.drop(columns='churn')
    _, X_test, _, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )

    preprocessor = DataPreprocessor()
    preprocessor.load_preprocessor(os.path.join(MODELS_DIR, 'preprocessor.pkl'))
    X_test_prepared = preprocessor.transform(X_test)
    y_true = y_test.to_numpy()

    frames = []
    for filename in sorted(os.listdir(MODELS_DIR)):
        if not filename.endswith('.pkl') or filename in ('preprocessor.pkl', 'best_model.pkl'):
            continue
        stem = filename[:-4]
        name = MODEL_NAME_MAP.get(stem, stem.replace('_', ' ').title())
        model = joblib.load(os.path.join(MODELS_DIR, filename))
        proba = model.predict_proba(X_test_prepared)[:, 1]
        print(f'{name:<22} holdout ROC-AUC = {roc_auc_score(y_true, proba):.4f}')
        frames.append(pd.DataFrame({
            'Model': name,
            'True_Label': y_true,
            'Probability': proba.round(5),
        }))

    pd.concat(frames, ignore_index=True).to_csv(OUTPUT_PATH, index=False)
    print(f'Saved {OUTPUT_PATH}')


if __name__ == '__main__':
    main()
