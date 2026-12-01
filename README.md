# NYC Taxi Tip Propensity ML

An end-to-end, leakage-safe machine-learning project using the complete NYC TLC Yellow Taxi January 2023 Parquet file. The model predicts whether a credit-card trip will have a tip rate of at least 20%.

## Why this problem matters

Taxi operators and mobility analysts can use a propensity score to understand service, payment, route, and time patterns associated with higher tips. The score is descriptive and operational—not a causal claim and not a score about an individual passenger.

## Repository layout

```text
nyc_taxi_ml/
├── data/                 raw download, processed Parquet, data card, manifest
├── notebooks/            clean, executable notebooks for sections 01–07
├── src/                  download, feature engineering, training, evaluation
├── models/               fitted pipeline and model metadata
├── app/                  multi-page Streamlit dashboard
├── reports/              figures, final report, checklist
├── requirements.txt
├── DATA_PROVENANCE.md
└── README.md
```

## Reproduce from scratch

```bash
python3 -m pip install -r requirements.txt
python3 src/download_data.py
python3 src/pipeline.py
jupyter nbconvert --to notebook --execute notebooks/01_end_to_end.ipynb --output executed_01_end_to_end.ipynb
streamlit run app/streamlit_app.py
```

The download script uses the official TLC Parquet URL in `DATA_PROVENANCE.md`. The pipeline prints row counts at raw, cleaned, train, validation, and test stages, logs runtime and peak RSS, writes compact aggregates for the app, and saves `models/tip_propensity_pipeline.joblib`.

## Modeling choices

The full file is processed with Polars. A chronological split prevents future trips from informing earlier predictions. The label is a credit-card trip with `tip_amount / fare_amount >= 0.20`; tip and settlement amount columns are removed before modeling. Three models are compared: SGD logistic loss, HistGradientBoosting, and LightGBM when installed. Default models are evaluated before a small, documented full-training hyperparameter search. The final untouched test period is evaluated once at the end.

## App

The upgraded Streamlit app loads only the fitted pipeline, metadata, precomputed figures, and small aggregate files. It uses a premium three-zone layout: stacked KPI cards in the sidebar, charts and results in the center stage, and a compact status header. It has Overview, Data Explorer, EDA, Model Comparison, Reliability, Explainability, Live Prediction, and Methodology pages. The dashboard includes an original lightweight SVG hero asset, Plotly treemaps/heatmaps/time-series/gauges, written insights under charts, status badges, downloadable prediction CSVs, and validation for missing, invalid, and out-of-range inputs.

Screenshot evidence for every page, including a submitted prediction result, is in `reports/screenshots/`. The final verification exercised all eight pages, a valid prediction, missing fields, non-numeric values, and out-of-range/unknown zone IDs. The browser smoke test completed without page or console errors.

## Deployment

For Streamlit Community Cloud, upload this repository, set the main file to `app/streamlit_app.py`, and use Python 3.11. The repository intentionally excludes raw Parquet from the deployed runtime. Run `python3 src/pipeline.py` locally first so `models/` and `data/processed/` contain the small runtime artifacts.

## Requirement mapping

See `reports/REQUIREMENT_CHECKLIST.md` for a cell/page/report mapping of the supplied 8-section checklist. See `reports/final_report.md` for findings generated from the actual run; numbers are never hard-coded before the pipeline executes.
