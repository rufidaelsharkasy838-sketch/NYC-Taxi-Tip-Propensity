# Requirement checklist

| Supplied requirement | Evidence |
|---|---|
| 2M+ real public rows; exact source, license, collection, limitations | `DATA_PROVENANCE.md`; `src/download_data.py`; `data/raw/manifest.json` |
| Full-data loading and scalable processing | `src/pipeline.py` uses Polars Parquet; runtime row counts printed at raw, cleaned, train, validation, test |
| Runtime and memory | `src/pipeline.py` logs `runtime_sec` and `rss_mb`; `models/metadata.json` |
| Sections 01–02: problem, data understanding, cleaning | `notebooks/01_end_to_end.ipynb`, cells 1–6; `reports/final_report.md` sections 1–2 |
| Section 03: univariate, bivariate, multivariate EDA and insights | notebook cells 7–10; `app/streamlit_app.py` EDA page; `reports/figures/` |
| Section 04: leakage-safe split, train-only fit, features, imbalance | `src/pipeline.py`; notebook cells 11–13; `reports/final_report.md` section 3 |
| Section 05: three models, defaults before tuning, timing and comparison | pipeline model loop and `reports/metrics.json`; app Model Comparison page; report section 4 |
| Section 06: metrics, error analysis, reliability | `reports/metrics.json`; app Reliability page; report section 5 |
| Section 07: SHAP/XAI global and local explanation | notebook cell 15; `reports/feature_importance.csv`; app Explainability page; report section 6 |
| Section 08: complete fitted pipeline, validation, prediction, deployment | `models/tip_propensity_pipeline.joblib`; app Live Prediction page; `README.md` |
| Premium multi-page dashboard and fast startup | `app/streamlit_app.py`, `.streamlit/config.toml`, `app/assets/hero.svg`; precomputed compact Parquet aggregates |
| Mandatory three-zone layout, KPI rail, charts/results center, header context | Every redesigned app page in `app/streamlit_app.py`; screenshots in `reports/screenshots/` |
| Dashboard pages 1–8 | Overview, Data Explorer, EDA, Model Comparison, Reliability, Explainability, Live Prediction, Methodology; screenshots in `reports/screenshots/` |
| Valid, invalid, missing, and unknown-category input handling | `validate_payload()` and Live Prediction page; direct test output recorded during final verification |
| Reproducibility, no leakage, app tests | fixed seed 42, chronological split, excluded settlement fields, `reports/demo_script.md` |
