# app/components/batch_prediction.py
import streamlit as st
import pandas as pd
import plotly.express as px

from src.prediction_policy import (
    CHURN_DECISION_THRESHOLD,
    HIGH_RISK_THRESHOLD,
    LOW_RISK_THRESHOLD,
)

RESULT_KEY = "batch_prediction_results"
FILE_KEY = "batch_prediction_file_id"

RISK_COLORS = {'Low': '#2ECC71', 'Medium': '#F39C12', 'High': '#E74C3C'}
HIGH_RISK_LABELS = {'high', 'високий'}


class BatchPredictionComponent:
    """Component for batch prediction (compact: tabs + persisted results)"""

    REQUIRED_COLUMNS = [
        'is_tv_subscriber', 'is_movie_package_subscriber', 'subscription_age',
        'bill_avg', 'remaining_contract',
        'service_failure_count', 'download_avg', 'upload_avg', 'download_over_limit'
    ]

    def __init__(self, predictor):
        self.predictor = predictor

    def render(self):
        st.caption(
            f"Churn cutoff: {CHURN_DECISION_THRESHOLD:.0%} (equal-cost assumption). "
            f"Risk bands: Low < {LOW_RISK_THRESHOLD:.0%}, "
            f"Medium < {HIGH_RISK_THRESHOLD:.0%}, High >= {HIGH_RISK_THRESHOLD:.0%}."
        )

        with st.expander("Required CSV columns", expanded=False):
            st.markdown(
                "`" + "`, `".join(self.REQUIRED_COLUMNS) + "`  \n"
                "`download_over_limit` must be an integer count, 0-7."
            )

        uploaded_file = st.file_uploader(
            "Upload CSV file", type=['csv'],
            key=f"batch_uploader_{st.session_state.get('reset_counter', 0)}",
            help="File must contain the same columns as the training data"
        )

        if uploaded_file is None:
            st.session_state.pop(RESULT_KEY, None)
            st.session_state.pop(FILE_KEY, None)
            return

        file_id = f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.get(FILE_KEY) != file_id:
            # a new file was uploaded -> drop old results
            st.session_state.pop(RESULT_KEY, None)
            st.session_state[FILE_KEY] = file_id

        try:
            data = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Error occurred while processing the file: {e}")
            return

        has_results = RESULT_KEY in st.session_state

        with st.expander(f"Data preview ({len(data)} customers)", expanded=not has_results):
            st.dataframe(data.head(10), height=260)

        if not self._validate_columns(data):
            return

        if st.button("Predict", type="primary"):
            try:
                with st.spinner("Processing data..."):
                    st.session_state[RESULT_KEY] = self.predictor.predict_batch(data)
            except Exception as e:
                st.error(f"Error occurred while processing the file: {e}")
                return

        results = st.session_state.get(RESULT_KEY)
        if results is not None:
            self._display_batch_results(results)

    def _validate_columns(self, data):
        missing_cols = [col for col in self.REQUIRED_COLUMNS if col not in data.columns]
        if missing_cols:
            st.warning(f"Missing columns: {missing_cols}")
            return False
        raw_counts = data['download_over_limit']
        counts = pd.to_numeric(raw_counts, errors='coerce')
        invalid_counts = raw_counts.notna() & (
            counts.isna() | (counts < 0) | (counts > 7) | (counts % 1 != 0)
        )
        if invalid_counts.any():
            st.warning("`download_over_limit` must be an integer count between 0 and 7.")
            return False
        return True

    def _display_batch_results(self, results):
        churn_count = int(results['churn_prediction'].sum())
        high_risk = int(
            results['risk_level'].str.strip().str.lower().isin(HIGH_RISK_LABELS).sum()
        )

        tab_overview, tab_table = st.tabs(["Overview", "Detailed results"])

        with tab_overview:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Predicted Churn", f"{churn_count} customers")
            c2.metric("Churn Rate", f"{churn_count / len(results) * 100:.1f}%")
            c3.metric("High Risk", f"{high_risk} customers")
            if 'model_used' in results.columns:
                c4.metric("Model", results['model_used'].iloc[0])

            col_pie, col_hist = st.columns(2)

            with col_pie:
                risk_counts = results['risk_level'].value_counts().reset_index()
                risk_counts.columns = ['Risk Level', 'Count']
                fig_pie = px.pie(
                    risk_counts, values='Count', names='Risk Level',
                    color='Risk Level', color_discrete_map=RISK_COLORS, hole=0.4,
                )
                fig_pie.update_traces(
                    textposition='inside', textinfo='percent+label',
                    hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>'
                )
                fig_pie.update_layout(
                    title=dict(text="Risk distribution", font=dict(size=14)),
                    showlegend=False, margin=dict(t=40, b=10, l=10, r=10), height=300,
                )
                st.plotly_chart(fig_pie, width='stretch', key="batch_pie")

            with col_hist:
                fig_hist = px.histogram(
                    results, x='churn_probability', nbins=20, color='risk_level',
                    color_discrete_map=RISK_COLORS,
                    category_orders={'risk_level': ['Low', 'Medium', 'High']},
                )
                fig_hist.update_layout(
                    title=dict(text="Churn probability", font=dict(size=14)),
                    xaxis_title=None, yaxis_title='Customers',
                    xaxis=dict(tickformat='.0%', range=[0, 1]),
                    legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1, title=None),
                    margin=dict(t=40, b=10, l=10, r=10), height=300, bargap=0.05,
                )
                st.plotly_chart(fig_hist, width='stretch', key="batch_hist")

        with tab_table:
            st.download_button(
                label="Download Results (CSV)",
                data=results.to_csv(index=False),
                file_name="churn_predictions.csv",
                mime="text/csv",
            )
            st.dataframe(results, width='stretch', hide_index=True, height=380)