# app/components/single_prediction.py
import streamlit as st

from src.prediction_policy import (
    CHURN_DECISION_THRESHOLD,
    HIGH_RISK_THRESHOLD,
    LOW_RISK_THRESHOLD,
)

RESULT_KEY = "single_prediction_result"


class SinglePredictionComponent:
    """Component for single customer prediction.

    Layout: the form is on the left, the result is on the right,
    so everything fits on one screen without scrolling.
    """

    def __init__(self, predictor, visualizer):
        self.predictor = predictor
        self.visualizer = visualizer

    def render(self):
        st.caption(
            f"Churn cutoff: {CHURN_DECISION_THRESHOLD:.0%} (equal-cost assumption). "
            f"Risk bands: Low < {LOW_RISK_THRESHOLD:.0%}, "
            f"Medium < {HIGH_RISK_THRESHOLD:.0%}, High >= {HIGH_RISK_THRESHOLD:.0%}."
        )

        form_col, result_col = st.columns([1.15, 1], gap="large")

        with form_col:
            customer_data = self._render_form()

        with result_col:
            if customer_data is not None:
                try:
                    st.session_state[RESULT_KEY] = self.predictor.predict_single(customer_data)
                except Exception as e:
                    st.session_state.pop(RESULT_KEY, None)
                    st.error(f"Error during prediction: {e}")

            result = st.session_state.get(RESULT_KEY)
            if result is None:
                st.info("Fill in the customer data and click **Predict Churn**. "
                        "The result will appear here.")
            else:
                self._display_results(result)

    def _render_form(self):
        """Returns customer_data dict when submitted, otherwise None."""
        n = st.session_state.get("reset_counter", 0)
        with st.form(f"single_customer_form_{n}", border=True):
            c1, c2, c3 = st.columns(3)

            with c1:
                st.markdown("**Subscription**")
                is_tv = st.selectbox(
                    "TV Subscription", [0, 1],
                    format_func=lambda x: "Yes" if x else "No",
                    key=f"s_tv_{n}"
                )
                is_movie = st.selectbox(
                    "Movie Package", [0, 1],
                    format_func=lambda x: "Yes" if x else "No",
                    key=f"s_movie_{n}"
                )
                subscription_age = st.number_input(
                    "Duration (months)",
                    min_value=0.0, max_value=120.0, value=12.0, step=0.5, key=f"s_age_{n}"
                )

            with c2:
                st.markdown("**Usage**")
                service_failures = st.number_input(
                    "Service Failures",
                    min_value=0, max_value=50, value=0, step=1, key=f"s_fail_{n}"
                )
                download_avg = st.number_input(
                    "Avg Download (Mbps)",
                    min_value=0.0, max_value=500.0, value=20.0, step=5.0, key=f"s_down_{n}"
                )
                upload_avg = st.number_input(
                    "Avg Upload (Mbps)",
                    min_value=0.0, max_value=100.0, value=5.0, step=1.0, key=f"s_up_{n}"
                )

            with c3:
                st.markdown("**Contract**")
                remaining_contract = st.number_input(
                    "Remaining (months)",
                    min_value=0.0, max_value=36.0, value=6.0, step=0.5, key=f"s_rem_{n}"
                )
                bill_avg = st.number_input(
                    "Average Bill",
                    min_value=0.0, max_value=500.0, value=50.0, step=5.0, key=f"s_bill_{n}"
                )
                download_over_limit = st.selectbox(
                    "Times Over Download Limit", list(range(8)),
                    help="This training field is a count with observed values from 0 to 7.",
                    key=f"s_over_{n}"
                )

            submitted = st.form_submit_button("Predict Churn", type="primary", use_container_width=True)

        if not submitted:
            return None

        return {
            'is_tv_subscriber': is_tv,
            'is_movie_package_subscriber': is_movie,
            'subscription_age': subscription_age,
            'bill_avg': bill_avg,
            'remaining_contract': remaining_contract,
            'service_failure_count': service_failures,
            'download_avg': download_avg,
            'upload_avg': upload_avg,
            'download_over_limit': download_over_limit,
        }

    def _display_results(self, result):
        """Compact result panel: metrics (2x2), gauge, recommendation."""
        prob = result['probability']
        pred = result['prediction']
        risk = result['risk_level']

        m1, m2 = st.columns(2)
        m1.metric("Churn Probability", f"{prob*100:.1f}%")
        m2.metric("Risk Level", risk)
        m3, m4 = st.columns(2)
        m3.metric("Prediction", "Churn" if pred else "Stay")
        m4.metric("Confidence", f"{max(prob, 1-prob)*100:.1f}%")

        st.plotly_chart(
            self.visualizer.plot_risk_gauge_compact(prob),
            width='stretch',
            key="single_gauge",
        )

        rec = self.visualizer.get_recommendation(prob)
        body = f"**{rec['title']}**\n\n" + "\n".join(f"- {a}" for a in rec['actions'])
        if rec['type'] == 'error':
            st.error(body)
        elif rec['type'] == 'warning':
            st.warning(body)
        else:
            st.success(body)