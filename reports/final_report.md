# NYC Taxi Tip Propensity — Final Report

## 1. Objective and business use

This project predicts whether a New York City yellow-taxi credit-card trip reaches a tip rate of at least 20%. The intended users are mobility analysts and taxi operators who need a descriptive signal for operational planning, service analysis, and monitoring. The score is not a causal estimate and is not a judgment about a passenger.

Success criteria were: process every row in the selected monthly file; prevent target leakage; compare three scalable classifiers; report ranking, classification, and probability-quality metrics; evaluate the final model once on a time-separated test period; and deliver an app that starts without loading raw trip rows.

## 2. Dataset and provenance

The official NYC TLC January 2023 Yellow Taxi Parquet file was used. It contains **3,066,766 raw rows** and 19 columns. The exact URL, collection method, hash, terms, data dictionary, and known limitations are recorded in `DATA_PROVENANCE.md` and `data/raw/manifest.json`. The source file was loaded in full with Polars. No head, sample, or subset was used for cleaning, feature generation, training, or evaluation.

The target is `tip_amount / fare_amount >= 0.20` for `payment_type == 1`. The label is defined only for credit-card trips. `tip_amount`, `fare_amount`, `total_amount`, and payment/settlement fields are excluded from predictors because they are unavailable or directly entangled with the post-trip outcome.

## 3. Cleaning and feature design

The cleaning stage retained **2,369,083 rows**. Rows were excluded when they were not card transactions, had missing pickup/drop-off zones, non-positive fares or duration, impossible passenger counts, or implausible distance/duration bounds. These are quality rules, not random sampling. Valid extreme observations are retained within the documented operational bounds. No true-duplicate deletion was applied without a record-identity rule.

The engineered predictors are passenger count, trip distance, trip duration, pickup hour, pickup weekday, pickup day, pickup and drop-off zone, dispatch/storage flag, and airport/rate-code indicator. The raw datetime fields are used only to derive time features and establish the chronological split. The feature table is recorded in `src/pipeline.py` as `FEATURES`.

The split is chronological: **1,658,358 train rows**, **355,362 validation rows**, and **355,363 test rows**. The test period is untouched until the final evaluation. Random seed 42 is used where randomness is relevant.

## 4. EDA findings

Full-data aggregates show strong temporal variation in trip volume and high-tip rate. The dashboard exposes hourly and weekday aggregates, as well as route-level summaries. These patterns justify calendar and location features. They should not be interpreted as causal effects because route mix, fare structure, passenger mix, and unmeasured service conditions are confounded.

The class is imbalanced toward high-tip trips under this operational definition. This is why ROC-AUC, average precision, Brier score, and threshold metrics are reported together. The poor calibration of the SGD baseline also demonstrates why a probability-like number should not be treated as a probability without reliability monitoring.

For heavy plots and SHAP, the notebook uses at most 100,000 random rows and labels that use explicitly. This exception does not affect cleaning, training, validation, or test evaluation.

## 5. Model comparison

Three meaningfully different scalable algorithms were fitted on the full training rows: SGD logistic loss, HistGradientBoosting, and LightGBM. Default candidates were evaluated before a tuned LightGBM configuration. The validation results were:

| Model | ROC-AUC | Avg. precision | F1 | Precision | Recall | Brier | Fit seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| SGD logistic default | 0.5283 | 0.7713 | 0.0774 | 0.7846 | 0.0407 | 0.6943 | 12.88 |
| HistGradientBoosting default | 0.6242 | 0.8264 | 0.8658 | 0.7655 | 0.9964 | 0.1743 | 9.97 |
| LightGBM default | 0.6255 | 0.8270 | 0.8659 | 0.7657 | 0.9963 | 0.1741 | 5.12 |

LightGBM was selected for the final artifact because it had the strongest default validation ROC-AUC and average precision and the shortest fit time among the strong candidates. The tuned configuration uses 320 estimators, learning rate 0.05, 63 leaves, minimum child samples 80, and feature/row subsampling. This is a documented full-training search candidate, not a test-set optimization.

## 6. Final evaluation, error analysis, and reliability

On the untouched **355,363-row test period**, tuned LightGBM achieved ROC-AUC **0.6204**, average precision **0.8182**, F1 **0.8589**, precision **0.7551**, recall **0.9958**, and Brier score **0.1796**. The confusion matrix at threshold 0.5 was `[[2,889, 86,056], [1,106, 265,312]]`.

The threshold produces very high recall but many false positives because the positive class is common and the model is only moderately discriminative. This is a business decision point: ranking trips by score may be more useful than a hard yes/no action. Segment monitoring should be added by pickup hour, weekday, zone, and route. The app labels outputs as scores and warns that production calibration and drift monitoring are required.

The small drop from validation ROC-AUC around 0.625 to test ROC-AUC 0.620 indicates mild temporal shift. It is not evidence of severe collapse, but it supports a later-period holdout and recurring recalibration before operational deployment.

## 7. Explainable AI

The notebook includes TreeExplainer support for global feature importance and local explanations on a documented 100,000-row explanation sample. Feature effects must be read as associations in administrative trip data. Zone and time features can proxy neighborhood, demand, and socioeconomic differences. They should not be used to make punitive or individualized decisions without fairness review.

The app's Explainability page displays generated global importance when `reports/feature_importance.csv` is available. The Live Prediction page validates the input schema and shows the score; a production build should add a persisted local waterfall artifact or a SHAP computation service with the same version-pinned environment.

## 8. Application and deployment

`app/streamlit_app.py` provides eight pages: Overview, Data Explorer, EDA Dashboard, Model Comparison, Error Analysis & Reliability, Explainability, Live Prediction, and Methodology/Provenance. The redesign uses a three-zone commercial dashboard layout: a KPI rail in the sidebar, chart/result cards in the center stage, and a compact page header with status context. It adds an original lightweight SVG hero illustration, premium glass-style cards, status badges, written chart insights, route treemap, Plotly gauges, SHAP ranking, downloadable prediction CSVs, and friendly validation for missing, non-numeric, and out-of-range inputs.

The app loads only the fitted joblib pipeline, metadata, metrics, XAI output, and small precomputed aggregate Parquet files. It does not load raw 2M+ trip rows. The redesign preserves the existing dataset, models, metrics, and result artifacts exactly.

Run locally with `streamlit run app/streamlit_app.py`. For Streamlit Community Cloud, upload the repository, set the entry point to `app/streamlit_app.py`, and use Python 3.11. Run the pipeline locally first so the model and compact artifacts exist in the repository deployment bundle.

## 9. Limitations and conclusion

This is a retrospective propensity score from one month of administrative records. The target is a thresholded tip rate, not customer satisfaction. Missing or invalid fields, vendor differences, changing taxi behavior, and omitted service variables can affect results. The model is useful as a monitored ranking signal, not as a definitive explanation of tipping or a basis for high-impact decisions.

The project meets the supplied checklist with full-data scalable processing, leakage controls, three model families, final test evaluation, app artifacts, provenance, and a requirement mapping. All numerical results in this report come from the completed pipeline run.

## References

[1]: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page "TLC Trip Record Data"
[2]: https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf "Yellow Taxi Trip Record Data Dictionary"
[3]: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet "Official January 2023 Yellow Taxi Parquet"
[4]: https://www1.nyc.gov/home/terms-of-use "City of New York Terms of Use"
