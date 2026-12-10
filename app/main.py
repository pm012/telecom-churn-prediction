# app/main.py
import streamlit as st
import pandas as pd
import sys
import os
from datetime import datetime

current_dir = os.path.dirname(os.path.abspath(__file__))  # 'app' folder
project_root = os.path.dirname(current_dir)               # project root
if project_root not in sys.path:
    sys.path.append(project_root)

favicon_path = os.path.join(current_dir, "assets", "favicon.png")

# FIRST CALL TO STREAMLIT (Mandatory!)
st.set_page_config(
    page_title="Prediction of Customer Churn",
    page_icon=favicon_path,
    layout="wide",
    initial_sidebar_state="expanded"
)

from app.core.model_manager import ModelManager
from app.core.predictor import ChurnPredictor
from app.core.visualizer import ResultVisualizer
from app.components.sidebar import Sidebar
from app.components.single_prediction import SinglePredictionComponent
from app.components.batch_prediction import BatchPredictionComponent
from app.components.model_comparison import ModelComparisonComponent

# --- Compact layout: less empty space at the top/bottom, tighter gaps ---
st.markdown(
    """
    <style>
        .block-container { padding-top: 2.5rem; padding-bottom: 1rem; }
        div[data-testid="stVerticalBlock"] { gap: 0.6rem; }
        div[data-testid="stMetricValue"] { font-size: 1.5rem; }
        h1 { padding: 0 0 0.25rem 0; }
        h2, h3 { padding-top: 0.25rem; padding-bottom: 0.25rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialization of the model manager
model_manager = ModelManager()
models, preprocessor, model_results = model_manager.load_all_models()

if not models:
    st.title("Prediction of Customer Churn")
    st.error("Failed to load any models. Please ensure models exist in the 'models' directory.")
    st.stop()

available_models = list(models.keys())

# Sidebar (mode + model selection + metrics + reset)
selected_model, mode = Sidebar.render(available_models, model_results)

if selected_model is None:
    selected_model = available_models[0]

# --- Compact header: title and model on one line, description as caption ---
head_left, head_right = st.columns([3, 2], vertical_alignment="bottom")
with head_left:
    st.title("Prediction of Customer Churn")
with head_right:
    st.markdown(f"##### \U0001F449 Model: **{selected_model}**")

st.caption(
    "Machine-learning prediction of customer churn probability. "
    "Technologies: Python, Streamlit, Scikit-learn, LightGBM, XGBoost, Pandas."
)

# Initializing components
model = models[selected_model]
predictor = ChurnPredictor(model, preprocessor, model_name=selected_model)
visualizer = ResultVisualizer()

# --- Tabs instead of one long page ---
tab_predict, tab_models = st.tabs(["Prediction", "Model comparison"])

with tab_predict:
    if mode == "Single Client":
        SinglePredictionComponent(predictor, visualizer).render()
    else:
        BatchPredictionComponent(predictor).render()

with tab_models:
    ModelComparisonComponent.render(model_results, selected_model, models, preprocessor.feature_columns)

# Footer
st.caption(f"© {datetime.now().year} Serhii Kroshka. All rights reserved.")
