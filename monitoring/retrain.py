"""Candidate-only retraining with an explicitly later, synthetic labelled snapshot. No auto-promotion."""
import sys,hashlib
from pathlib import Path
import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from check import ROOT,audit
FEATURES=['days_since_activity','attendance_90d','savings_frequency_90d','attendance_unknown','savings_unknown']
if len(sys.argv)!=2:raise SystemExit('Usage: python monitoring/retrain.py later_training_DEMO.csv')
p=Path(sys.argv[1]);d=pd.read_csv(p)
if not d.household_id.astype(str).str.startswith('DEMO-').all():raise ValueError('Only DEMO records')
if d.household_id.duplicated().any():raise ValueError('One row per household required')
if not d.target_inactive_90d.isin([0,1]).all():raise ValueError('Complete binary outcome required')
dates=pd.to_datetime(d.decision_date,errors='raise')
if dates.min()<=pd.Timestamp('2025-09-30'):raise ValueError('Must use a later cohort')
unique=sorted(dates.unique())
if len(unique)<3:raise ValueError('At least three distinct dates for temporal train/validation/test')
tr=dates<unique[-2]; va=dates==unique[-2]; te=dates==unique[-1]
if min(tr.sum(),va.sum(),te.sum())<30:raise ValueError('Insufficient cohort rows')
if any(d.loc[s,'target_inactive_90d'].nunique()!=2 for s in [tr,va,te]):raise ValueError('Each cohort requires both classes')
import mlflow,mlflow.sklearn
mlflow.set_tracking_uri('sqlite:///'+str(ROOT/'monitoring/retraining.db'))
mlflow.set_experiment('DREAMS_retraining_candidates')
m=Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler()),('model',RandomForestClassifier(n_estimators=200,max_depth=3,min_samples_leaf=10,random_state=42,n_jobs=2))])
with mlflow.start_run():
    mlflow.log_params({'input_hash':hashlib.sha256(p.read_bytes()).hexdigest(),'approval':'NOT_FOR_DEPLOYMENT','train':int(tr.sum()),'validation':int(va.sum()),'test':int(te.sum())})
    m.fit(d.loc[tr,FEATURES],d.loc[tr,'target_inactive_90d'])
    mlflow.log_metric('validation_auc',roc_auc_score(d.loc[va,'target_inactive_90d'],m.predict_proba(d.loc[va,FEATURES])[:,1]))
    test=d.loc[te].copy(); test['y_true']=test.target_inactive_90d;test['forest_probability']=m.predict_proba(test[FEATURES])[:,1]
    metrics,_=audit(test)
    mlflow.log_metrics({'test_auc':metrics['auc'],'test_precision_at_k':metrics['precision_at_k'],'age_fnr_gap':metrics['age_band']['fnr_gap']})
    mlflow.sklearn.log_model(m,name='candidate',registered_model_name='DREAMS_Retraining_Candidate')
    mlflow.set_tag('approval','NOT_FOR_DEPLOYMENT')
print('Candidate logged. No serving model modified. Human review required.')
