# Data provenance

## Dataset selected

**NYC TLC Yellow Taxi Trip Record Data, January 2023**. The project downloads the official Parquet file from:

- Raw file: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet
- Official landing page: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- Yellow-trip data dictionary: https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf
- Public data catalog mirror and metadata: https://registry.opendata.aws/nyc-tlc-trip-records-pds/

The file contains millions of licensed taxi trip records. The exact raw row count is recorded by `src/pipeline.py` after download, rather than invented in advance. January 2023 is intentionally used as a complete month, not a sample; all rows in the file are loaded, cleaned, split, and used by the pipeline.

## Collection method

The TLC publishes monthly Parquet files through its official public CDN. `src/download_data.py` downloads the complete monthly object with an HTTP request and records SHA-256, byte size, URL, and retrieval time in `data/raw/manifest.json`.

## License and terms

The official NYC Open Data terms apply to the material. The AWS open-data catalog lists the dataset license as the City of New York terms of use: https://www1.nyc.gov/home/terms-of-use. Users should review the current terms before redistribution or commercial use.

## Target and leakage policy

The ML task is binary classification: predict whether a cashless taxi trip will have a tip rate of at least 20%. The label is derived from `tip_amount / fare_amount` for trips with `payment_type == 1` (credit card). Predictors exclude `tip_amount`, `total_amount`, `fare_amount`, payment-related amounts, and any post-trip settlement field. Trip duration and calendar/time/location fields are available at prediction time. Because the dataset records completed trips, the model is a retrospective propensity score rather than a causal estimate.

## Limitations

The dataset is administrative trip-record data, not a random sample of New York travel. It may contain vendor errors, unusual trips, missing or invalid zone codes, and distribution shift over time. The target is an operational definition of a high tip, not customer sentiment. The app ships precomputed aggregates and a fitted model; it never loads raw 2M+ rows at startup.
