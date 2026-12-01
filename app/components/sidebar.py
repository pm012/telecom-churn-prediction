# app/components/sidebar.py
import streamlit as st

class Sidebar:
    """Component for the sidebar"""
    
    @staticmethod
    def render(available_models, model_results=None):
        """Displaying the sidebar. Returns (selected_model, mode)."""
        with st.sidebar:
            st.header("Settings")

            # === Working mode ===
            mode = st.radio(
                "Working mode:",
                ["Single Client", "Batch Processing (CSV file)"],
                key="working_mode"
            )

            st.divider()

            # Model selection
            if available_models:
                selected_model = st.selectbox(
                    "Select a model:",
                    available_models,
                    help="Select a model for prediction"
                )
            else:
                selected_model = None
                st.warning("Models not found. Please ensure models exist in the 'models' directory.")
            
            st.divider()
            
            # Displaying metrics for the selected model
            if selected_model and model_results is not None:
                st.subheader("Model Metrics")
                
                model_row = model_results[model_results['Model'] == selected_model]
                if not model_row.empty:
                    row = model_row.iloc[0]
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Accuracy", f"{row['accuracy']*100:.1f}%")
                        st.metric("Precision", f"{row['precision']*100:.1f}%")
                    with col2:
                        st.metric("Recall", f"{row['recall']*100:.1f}%")
                        st.metric("ROC-AUC", f"{row['roc_auc']:.4f}")
                    
                    st.progress(row['roc_auc'], text="ROC-AUC")
                else:
                    st.info("Metrics for this model not found")
            
            st.divider()
            
            # Reset button
            if st.button("Reset Results", use_container_width=True):
                st.cache_data.clear()
                # Drop stored results and bump the counter, which gives the
                # form and the file uploader new widget identities (= emptied)
                for key in ("single_prediction_result",
                            "batch_prediction_results",
                            "batch_prediction_file_id"):
                    st.session_state.pop(key, None)
                st.session_state["reset_counter"] = st.session_state.get("reset_counter", 0) + 1
                st.rerun()
            
            return selected_model, mode
    
    @staticmethod   
    def render_model_comparison(model_results, selected_model=None):
        """Displaying model comparison table (rendered in main area)."""
        if model_results is None or len(model_results) == 0:
            return
        
        st.caption("All trained models, sorted by ROC-AUC (best first). The current model is marked with \u25B6.")
        
        # Prepare display DataFrame
        display_df = model_results.copy()
        
        # Add star to selected model
        display_df['Model'] = display_df['Model'].apply(
            lambda x: f"\U000025B6\U0000FE0F {x}" if x == selected_model else x
        )
        
        # Format numeric columns
        display_df['accuracy'] = display_df['accuracy'].apply(lambda x: f"{x*100:.2f}%")
        display_df['precision'] = display_df['precision'].apply(lambda x: f"{x*100:.2f}%")
        display_df['recall'] = display_df['recall'].apply(lambda x: f"{x*100:.2f}%")
        display_df['f1'] = display_df['f1'].apply(lambda x: f"{x:.4f}")
        display_df['roc_auc'] = display_df['roc_auc'].apply(lambda x: f"{x:.4f}")
        
        # Rename columns
        display_df = display_df.rename(columns={
            'Model': 'Model',
            'accuracy': 'Accuracy',
            'precision': 'Precision',
            'recall': 'Recall',
            'f1': 'F1',
            'roc_auc': 'ROC-AUC',
        })
        
        # Select and order columns
        cols_order = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC']
        display_df = display_df[[c for c in cols_order if c in display_df.columns]]
        
        # Sort by ROC-AUC descending
        display_df = display_df.sort_values(
            'ROC-AUC',
            ascending=False,
        ).reset_index(drop=True)
        
        # Add rank
        display_df.insert(0, 'Rank', range(1, len(display_df) + 1))
        
        table_col, chart_col = st.columns([3, 2], gap="large")
        with table_col:
            st.dataframe(display_df, width='stretch', hide_index=True)
        with chart_col:
            chart_df = model_results.set_index('Model')['roc_auc'].sort_values(ascending=False)
            st.bar_chart(chart_df, height=300, width='stretch', color="#276ECA")
            st.caption(f"Selected: **{selected_model}**")