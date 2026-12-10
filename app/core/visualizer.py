# app/core/visualizer.py
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from src.prediction_policy import HIGH_RISK_THRESHOLD, LOW_RISK_THRESHOLD


class ResultVisualizer:
    """Visualization of prediction results"""

    @staticmethod
    def plot_risk_gauge_compact(probability):
        """Compact semicircle gauge (Plotly) - about 200px high."""
        if probability >= HIGH_RISK_THRESHOLD:
            bar_color = '#E74C3C'
        elif probability >= LOW_RISK_THRESHOLD:
            bar_color = '#F39C12'
        else:
            bar_color = '#2ECC71'

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={'suffix': '%', 'valueformat': '.1f'},
            gauge={
                'axis': {'range': [0, 100], 'ticksuffix': '%'},
                'bar': {'color': bar_color, 'thickness': 0.35},
                'steps': [
                    {'range': [0, LOW_RISK_THRESHOLD * 100], 'color': 'rgba(46,204,113,0.25)'},
                    {'range': [LOW_RISK_THRESHOLD * 100, HIGH_RISK_THRESHOLD * 100],
                     'color': 'rgba(243,156,18,0.25)'},
                    {'range': [HIGH_RISK_THRESHOLD * 100, 100], 'color': 'rgba(231,76,60,0.25)'},
                ],
            },
        ))
        fig.update_layout(height=210, margin=dict(t=30, b=10, l=30, r=30))
        return fig

    @staticmethod
    def plot_risk_gauge(probability):
        """Displaying the risk gauge (matplotlib, kept for compatibility)"""
        fig, ax = plt.subplots(figsize=(10, 2))
        gradient = np.linspace(0, 1, 100).reshape(1, -1)
        ax.imshow(gradient, cmap='RdYlGn_r', aspect='auto', extent=[0, 1, 0, 1])
        ax.axvline(x=probability, color='black', linewidth=3, linestyle='--')
        ax.text(probability, 0.5, f'{probability*100:.1f}%',
                ha='center', va='center', fontsize=20, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%'])
        ax.set_yticks([])
        ax.set_title('Probability of Customer Churn', fontsize=14, fontweight='bold')
        return fig

    @staticmethod
    def get_recommendation(probability):
        """Getting recommendations based on probability"""
        if probability >= HIGH_RISK_THRESHOLD:
            return {
                'type': 'error',
                'title': 'Act immediately to retain the customer!',
                'actions': [
                    'Propose a special discount or bonus',
                    'Conduct a satisfaction survey',
                    'Propose improvements to the service package'
                ]
            }
        elif probability >= LOW_RISK_THRESHOLD:
            return {
                'type': 'warning',
                'title': 'Recommendation: Monitor customer behavior',
                'actions': [
                    'Track changes in service usage',
                    'Periodically send offers',
                    'Maintain communication'
                ]
            }
        else:
            return {
                'type': 'success',
                'title': 'Client is satisfied, continue the current strategy',
                'actions': [
                    'Continue providing quality service',
                    'Inform about new services'
                ]
            }