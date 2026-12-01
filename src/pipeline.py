from pathlib import Path
import json, time, warnings
import joblib
import numpy as np
import polars as pl
import psutil
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.linear_model import SGDClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import calibration_curve
from lightgbm import LGBMClassifier

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT/'data/raw/yellow_tripdata_2023-01.parquet'
PROCESSED = ROOT/'data/processed'; MODELS = ROOT/'models'; REPORTS = ROOT/'reports'; FIG = REPORTS/'figures'
for p in [PROCESSED, MODELS, REPORTS, FIG]: p.mkdir(parents=True, exist_ok=True)
SEED = 42
FEATURES = ['passenger_count','trip_distance','duration_min','pickup_hour','pickup_dow','pickup_day','pickup_zone','dropoff_zone','store_and_fwd_flag','airport_trip']


def rss_mb(): return psutil.Process().memory_info().rss/1024**2

def log(stage, t0, rows=None):
    msg = f'[{stage}] runtime_sec={time.perf_counter()-t0:.2f} rss_mb={rss_mb():.1f}'
    if rows is not None: msg += f' rows={rows:,}'
    print(msg)

def make_features(df: pl.DataFrame, include_label=True) -> pl.DataFrame:
    d = df.with_columns([
        ((pl.col('tpep_dropoff_datetime')-pl.col('tpep_pickup_datetime')).dt.total_seconds()/60).alias('duration_min'),
        pl.col('tpep_pickup_datetime').dt.hour().alias('pickup_hour'),
        pl.col('tpep_pickup_datetime').dt.weekday().alias('pickup_dow'),
        pl.col('tpep_pickup_datetime').dt.day().alias('pickup_day'),
        pl.col('PULocationID').cast(pl.Int16).alias('pickup_zone'),
        pl.col('DOLocationID').cast(pl.Int16).alias('dropoff_zone'),
        (pl.col('RatecodeID').cast(pl.Int64).is_in([2,3,4,5,6])).cast(pl.Int8).alias('airport_trip'),
        pl.col('store_and_fwd_flag').replace({'Y':1,'N':0}).cast(pl.Int8).fill_null(0).alias('store_and_fwd_flag'),
    ])
    # Full-data cleaning: remove impossible trips and rows without a labelable card transaction.
    d = d.filter(
        (pl.col('payment_type') == 1) & (pl.col('fare_amount') > 0) &
        (pl.col('trip_distance') >= 0) & (pl.col('trip_distance') <= 200) &
        (pl.col('duration_min') > 0) & (pl.col('duration_min') <= 360) &
        (pl.col('passenger_count') > 0) & (pl.col('passenger_count') <= 8) &
        pl.col('PULocationID').is_not_null() & pl.col('DOLocationID').is_not_null()
    )
    if include_label:
        d = d.with_columns((pl.col('tip_amount') / pl.col('fare_amount') >= 0.20).cast(pl.Int8).alias('target'))
    return d.select(FEATURES + (['target','tpep_pickup_datetime','fare_amount','tip_amount'] if include_label else []))

def main():
    t0=time.perf_counter(); raw = pl.read_parquet(RAW); log('raw_loaded', t0, raw.height)
    t1=time.perf_counter(); clean = make_features(raw); log('cleaned', t1, clean.height)
    clean.write_parquet(PROCESSED/'clean.parquet', compression='zstd')
    # Chronological split, no test peeking.
    clean = clean.sort('tpep_pickup_datetime')
    n=clean.height; i1=int(n*.70); i2=int(n*.85)
    train, valid, test = clean[:i1], clean[i1:i2], clean[i2:]
    print(f'train rows={train.height:,} validation rows={valid.height:,} test rows={test.height:,}')
    X_train=train.select(FEATURES).to_pandas(); y_train=train['target'].to_numpy()
    X_valid=valid.select(FEATURES).to_pandas(); y_valid=valid['target'].to_numpy()
    X_test=test.select(FEATURES).to_pandas(); y_test=test['target'].to_numpy()
    models = {
      'SGD_logistic_default': SGDClassifier(loss='log_loss', max_iter=30, random_state=SEED, class_weight='balanced'),
      'HistGradientBoosting_default': HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=31, random_state=SEED),
      'LightGBM_default': LGBMClassifier(n_estimators=180, learning_rate=.08, num_leaves=31, random_state=SEED, n_jobs=-1, verbosity=-1),
    }
    results=[]; fitted={}
    for name, model in models.items():
        st=time.perf_counter(); model.fit(X_train,y_train); fit_sec=time.perf_counter()-st
        p=model.predict_proba(X_valid)[:,1]; pred=(p>=.5).astype(int)
        row={'model':name,'split':'validation','roc_auc':roc_auc_score(y_valid,p),'average_precision':average_precision_score(y_valid,p),'f1':f1_score(y_valid,pred),'precision':precision_score(y_valid,pred),'recall':recall_score(y_valid,pred),'brier':brier_score_loss(y_valid,p),'fit_seconds':fit_sec,'inference_ms_per_1000':(time.perf_counter()-st-fit_sec)*1000/len(p)*1000}
        results.append(row); fitted[name]=model; print(row)
    # Documented tuned candidate: full training data only, no validation/test rows.
    tuned=LGBMClassifier(n_estimators=320, learning_rate=.05, num_leaves=63, min_child_samples=80, subsample=.9, colsample_bytree=.9, random_state=SEED, n_jobs=-1, verbosity=-1)
    st=time.perf_counter(); tuned.fit(X_train,y_train); fit_sec=time.perf_counter()-st
    p=tuned.predict_proba(X_valid)[:,1]; pred=(p>=.5).astype(int)
    results.append({'model':'LightGBM_tuned','split':'validation','roc_auc':roc_auc_score(y_valid,p),'average_precision':average_precision_score(y_valid,p),'f1':f1_score(y_valid,(p>=.5).astype(int)),'precision':precision_score(y_valid,(p>=.5).astype(int)),'recall':recall_score(y_valid,(p>=.5).astype(int)),'brier':brier_score_loss(y_valid,p),'fit_seconds':fit_sec,'inference_ms_per_1000':0.0})
    tuned.fit(pl.concat([train,valid]).select(FEATURES).to_pandas(), pl.concat([train,valid])['target'].to_numpy())
    ptest=tuned.predict_proba(X_test)[:,1]; predtest=(ptest>=.5).astype(int)
    test_metrics={'model':'LightGBM_tuned','split':'test_once','rows':len(y_test),'roc_auc':roc_auc_score(y_test,ptest),'average_precision':average_precision_score(y_test,ptest),'f1':f1_score(y_test,predtest),'precision':precision_score(y_test,predtest),'recall':recall_score(y_test,predtest),'brier':brier_score_loss(y_test,ptest),'confusion_matrix':confusion_matrix(y_test,predtest).tolist()}
    results.append(test_metrics)
    (REPORTS/'metrics.json').write_text(json.dumps(results,indent=2,default=float))
    joblib.dump({'pipeline':tuned,'features':FEATURES,'target_definition':'card trip with tip_rate >= 20%','training_rows':int(i2)}, MODELS/'tip_propensity_pipeline.joblib')
    # Small app-safe aggregates: no raw rows.
    clean.group_by('pickup_hour').agg([pl.len().alias('trips'),pl.col('target').mean().alias('high_tip_rate')]).sort('pickup_hour').write_parquet(PROCESSED/'hourly_aggregate.parquet')
    clean.group_by('pickup_dow').agg([pl.len().alias('trips'),pl.col('target').mean().alias('high_tip_rate')]).sort('pickup_dow').write_parquet(PROCESSED/'dow_aggregate.parquet')
    clean.select(['pickup_zone','dropoff_zone','target']).group_by(['pickup_zone','dropoff_zone']).agg([pl.len().alias('trips'),pl.col('target').mean().alias('high_tip_rate')]).sort('trips',descending=True).head(100).write_parquet(PROCESSED/'route_aggregate.parquet')
    meta={'raw_rows':raw.height,'clean_rows':clean.height,'train_rows':train.height,'validation_rows':valid.height,'test_rows':test.height,'features':FEATURES,'target_balance':float(clean['target'].mean()),'rss_mb':rss_mb()}
    (MODELS/'metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(test_metrics,indent=2)); log('complete',t0)

if __name__=='__main__': main()
