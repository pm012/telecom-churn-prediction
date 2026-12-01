# app/components/model_comparison.py
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

from src.prediction_policy import CHURN_DECISION_THRESHOLD
from app.components.sidebar import Sidebar

HOLDOUT_PATH = os.path.join('models', 'holdout_predictions.csv')
HIGHLIGHT = '#E74C3C'


@st.cache_data(show_spinner=False)
def load_holdout(path=HOLDOUT_PATH):
    """Holdout probabilities of all models (see src/export_holdout_predictions.py)."""
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def compute_roc_curves(holdout):
    curves = {}
    for model_name, grp in holdout.groupby('Model'):
        y, p = grp['True_Label'].to_numpy(), grp['Probability'].to_numpy()
        fpr, tpr, _ = roc_curve(y, p)
        curves[model_name] = (fpr, tpr, roc_auc_score(y, p))
    return curves


def _importance(model, feature_names):
    """Returns (Series of relative importance, kind) or (None, None)."""
    if hasattr(model, 'feature_importances_'):
        values, kind = np.asarray(model.feature_importances_, dtype=float), 'importance'
    elif hasattr(model, 'coef_'):
        values, kind = np.abs(np.asarray(model.coef_, dtype=float)).ravel(), 'coefficient'
    else:
        return None, None
    if len(values) != len(feature_names) or values.sum() == 0:
        return None, None
    return pd.Series(values / values.sum(), index=list(feature_names)), kind


class ModelComparisonComponent:
    """Model comparison tab: ranking, ROC curves, confusion matrix, feature importance."""

    @staticmethod
    def render(model_results, selected_model, models, feature_names):
        if model_results is None or len(model_results) == 0:
            st.info("No model results found.")
            return

        t_rank, t_roc, t_cm, t_fi = st.tabs(
            ["Ranking", "ROC curves", "Confusion matrix", "Feature importance"]
        )
        holdout = load_holdout()

        with t_rank:
            Sidebar.render_model_comparison(model_results, selected_model)
        with t_roc:
            ModelComparisonComponent._roc(holdout, selected_model)
        with t_cm:
            ModelComparisonComponent._confusion(holdout, selected_model)
        with t_fi:
            ModelComparisonComponent._feature_importance(models, selected_model, feature_names)

    @staticmethod
    def _missing_holdout():
        st.info(
            "Holdout predictions not found. Run once from the project root:\n\n"
            "`python -m src.export_holdout_predictions`"
        )

    @staticmethod
    def _roc(holdout, selected_model):
        if holdout is None:
            ModelComparisonComponent._missing_holdout()
            return
        zoom = st.toggle("Zoom into the top-left corner", value=True,
                         help="The curves are close to each other, zooming makes the differences visible.")
        curves = compute_roc_curves(holdout)
        fig = go.Figure()
        for name, (fpr, tpr, auc) in sorted(curves.items(), key=lambda kv: -kv[1][2]):
            is_sel = name == selected_model
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr, mode='lines', name=f"{name} ({auc:.3f})",
                line=dict(width=4 if is_sel else 1.5, color=HIGHLIGHT if is_sel else None),
                opacity=1 if is_sel else 0.75,
            ))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random',
                                 line=dict(dash='dash', color='gray', width=1)))
        fig.update_layout(
            xaxis_title='False Positive Rate', yaxis_title='True Positive Rate',
            xaxis=dict(range=[0, 0.3] if zoom else [0, 1]),
            yaxis=dict(range=[0.7, 1.0] if zoom else [0, 1.02]),
            legend=dict(title='Model (AUC)'),
            margin=dict(t=20, b=20, l=20, r=20), height=420,
        )
        st.plotly_chart(fig, width='stretch', key="cmp_roc")
        st.caption("Holdout set (20%, stratified). Selected model is the thick red line.")

    @staticmethod
    def _confusion(holdout, selected_model):
        if holdout is None:
            ModelComparisonComponent._missing_holdout()
            return
        grp = holdout[holdout['Model'] == selected_model]
        if grp.empty:
            st.info(f"No holdout predictions for {selected_model}. Re-run the export script.")
            return

        threshold = st.slider(
            "Decision threshold", 0.05, 0.95, float(CHURN_DECISION_THRESHOLD), 0.01,
            key="cmp_threshold",
            help=f"The app uses {CHURN_DECISION_THRESHOLD:.0%}. Move it to see the precision/recall trade-off.",
        )
        y = grp['True_Label'].to_numpy()
        pred = (grp['Probability'].to_numpy() >= threshold).astype(int)
        cm = confusion_matrix(y, pred, labels=[0, 1])

        left, right = st.columns([1, 1], gap="large")
        with left:
            fig = px.imshow(
                cm, text_auto=True, color_continuous_scale='Blues',
                x=['No Churn', 'Churn'], y=['No Churn', 'Churn'],
                labels=dict(x='Predicted', y='True', color='Customers'),
            )
            fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=340,
                              coloraxis_showscale=False)
            st.plotly_chart(fig, width='stretch', key="cmp_cm")
        with right:
            a, b = st.columns(2)
            a.metric("Precision", f"{precision_score(y, pred, zero_division=0)*100:.1f}%")
            b.metric("Recall", f"{recall_score(y, pred, zero_division=0)*100:.1f}%")
            c, d = st.columns(2)
            c.metric("F1", f"{f1_score(y, pred, zero_division=0):.3f}")
            d.metric("Missed churners", f"{cm[1, 0]}")
            st.caption("Lower threshold: fewer missed churners, more false alarms. "
                       "Higher threshold: the opposite.")

    @staticmethod
    def _feature_importance(models, selected_model, feature_names):
        model = models.get(selected_model) if models else None
        imp, kind = _importance(model, feature_names) if model is not None else (None, None)
        if imp is None:
            st.info(f"{selected_model} does not expose feature importances. "
                    "Select another model (e.g. LightGBM, Random Forest) in the sidebar.")
            return
        top = imp.sort_values(ascending=True).tail(10)
        fig = px.bar(
            x=top.values, y=top.index, orientation='h',
            labels=dict(x='Relative importance', y=''),
        )
        fig.update_traces(marker_color='#276ECA')
        fig.update_layout(xaxis=dict(tickformat='.0%'), margin=dict(t=10, b=10, l=10, r=10), height=360)
        st.plotly_chart(fig, width='stretch', key="cmp_fi")
        if kind == 'coefficient':
            st.caption("Share of absolute coefficients (comparable only if features are on the same scale).")
        else:
            st.caption(f"Top 10 features for {selected_model}, normalised to sum to 100%.")
