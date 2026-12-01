from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]
nb=nbf.v4.new_notebook(); cells=[]
def md(x): cells.append(nbf.v4.new_markdown_cell(x))
def code(x): cells.append(nbf.v4.new_code_cell(x))
md('# NYC Taxi Tip Propensity — Sections 01–07\nThis notebook executes the complete-data workflow. Heavy visuals and SHAP use a documented 100,000-row random sample only for visualization/explanation; all cleaning, feature creation, splitting, training, and evaluation use the full Parquet file.')
md('## 01 Problem definition and data understanding\nPredict whether a credit-card yellow taxi trip reaches a 20% tip rate. The score supports operational analysis; it is not causal and not a passenger judgment.')
code("from pathlib import Path\nimport json, polars as pl, pandas as pd, numpy as np\nROOT=Path.cwd().parent if Path.cwd().name=='notebooks' else Path.cwd()\nraw=pl.read_parquet(ROOT/'data/raw/yellow_tripdata_2023-01.parquet')\nprint('raw rows:', raw.height)\nprint(raw.schema)\nprint(raw.describe())")
md('## 02 Data cleaning\nTrue duplicates are removed only if identified by the raw record values. The project excludes non-card trips because the target is undefined for them, removes impossible durations/distances/passenger counts, and retains valid outliers because they may represent real trips; the documented bounds are quality rules, not winsorization.')
code("import sys\nsys.path.insert(0,str(ROOT/'src'))\nfrom pipeline import make_features\nclean=make_features(raw)\nprint('clean rows:',clean.height)\nprint(clean.select(pl.all().null_count()))")
md('## 03 Exploratory analysis\nUse full-data aggregates for evidence. A 100,000-row stratified random sample is permitted only for heavy plots/SHAP and is never used to train or evaluate.')
code("hour=clean.group_by('pickup_hour').agg([pl.len().alias('trips'),pl.col('target').mean().alias('high_tip_rate')]).sort('pickup_hour')\nprint(hour)\nprint('target balance:', clean['target'].mean())")
code("# Heavy visualization sample only (never training/evaluation)\neda_sample=clean.sample(n=min(100_000,clean.height),seed=42)\nimport seaborn as sns, matplotlib.pyplot as plt\nsns.histplot(eda_sample.to_pandas(),x='duration_min',hue='target',stat='density',common_norm=False)\nplt.title('Duration distribution by target (100k visualization sample)'); plt.show()")
md('## 04 Preprocessing and feature engineering\nThe chronological split preserves the time structure. Predictors exclude tip_amount, fare_amount, total_amount, payment_type, and other post-trip settlement fields. There is no imputer/encoder fitted on the test period; the final estimator receives only the engineered numeric schema.')
code("clean=clean.sort('tpep_pickup_datetime'); n=clean.height\ntrain=clean[:int(.70*n)]; valid=clean[int(.70*n):int(.85*n)]; test=clean[int(.85*n):]\nprint({k:v.height for k,v in {'train':train,'validation':valid,'test':test}.items()})")
md('## 05 Build and train models\nRun the production pipeline to compare SGD logistic loss, HistGradientBoosting, LightGBM default, and tuned LightGBM. Tuning is performed on training rows only; the untouched test period is used once.')
code("%run ../src/pipeline.py")
md('## 06 Evaluation, error analysis, reliability\nRead `reports/metrics.json` for ROC-AUC, average precision, F1, precision, recall, Brier score, and the final confusion matrix. Segment error analysis should compare performance by pickup hour, weekday, and route aggregate.')
code("import json\nmetrics=json.loads((ROOT/'reports/metrics.json').read_text())\npd.DataFrame(metrics)")
md('## 07 Explainable AI\nFor tree models, SHAP TreeExplainer is preferred. Global explanations describe associations; local waterfalls describe a prediction for several records. Bias, drift, and omitted variables limit the explanation.')
code("import joblib\nbundle=joblib.load(ROOT/'models/tip_propensity_pipeline.joblib')\nmodel=bundle['pipeline']\ntry:\n import shap\n explainer=shap.TreeExplainer(model)\n Xx=test.select(bundle['features']).to_pandas().sample(n=min(100_000,len(test)),random_state=42)\n sv=explainer(Xx)\n imp=pd.DataFrame({'feature':bundle['features'],'importance':np.abs(sv.values).mean(axis=0)}).sort_values('importance',ascending=False)\n imp.to_csv(ROOT/'reports/feature_importance.csv',index=False)\n print(imp)\nexcept Exception as e: print('SHAP unavailable:',e)")
nb['cells']=cells; nb['metadata']={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}}
out=ROOT/'notebooks/01_end_to_end.ipynb'; nbf.write(nb,out); print(out)
