# Demo outline

1. Launch with `streamlit run app/streamlit_app.py` and open Overview. Point out the hero banner, three-zone layout, stacked KPI rail, pipeline story, and responsive chart card.
2. Open Data Explorer and move the compact trip-volume filter. Explain that only the 24-row hourly aggregate is loaded by the app, never the raw Parquet.
3. Open EDA Dashboard. Use the Temporal, Route Intelligence, and Distribution Notes tabs; hover over the Plotly charts and read each written insight.
4. Open Model Comparison. Compare actual ROC-AUC, average precision, F1, runtime, and the selected tuned candidate.
5. Open Reliability. Show the one-time test metrics, actual confusion matrix, and recorded validation Brier scores; explain the score-versus-probability limitation.
6. Open Explainability. Discuss the SHAP importance ranking, 100K heavy-step sample note, and association/causality limitation.
7. Open Live Prediction with defaults. Verify the gauge, result card, local SHAP explanation, and downloadable CSV.
8. Test invalid inputs through the validation function: missing required key, non-numeric value, and unknown/out-of-range zone ID. Confirm a friendly message and no crash.
9. Finish on Methodology & Provenance for source, license, leakage policy, and deployment note.
