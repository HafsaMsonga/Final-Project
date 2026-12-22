from pathlib import Path
import json
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from src.api import app
from src.common import top_k
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'
RESULTS=json.loads((OUT/'results.json').read_text())
EXPLAIN=json.loads((OUT/'explanation_summary.json').read_text())
PRED=pd.read_csv(OUT/'test_predictions.csv').merge(pd.read_csv(ROOT/'data/protected_audit_DEMO.csv'),on='household_id',validate='one_to_one',sort=False)
PRED['sex_region']=PRED.sex+' / '+PRED.region
GROUPS=pd.read_csv(OUT/'fairness_groups.csv')
SUMMARY=pd.read_csv(OUT/'fairness_summary.csv')
FEATURE_LABELS={'days_since_activity':'Days since recorded activity','attendance_90d':'Attendance rate','savings_frequency_90d':'Savings frequency','attendance_unknown':'Unknown attendance records','savings_unknown':'Unknown savings records','missingindicator_days_since_activity':'No prior activity record','missingindicator_attendance_90d':'Attendance rate missing','missingindicator_savings_frequency_90d':'Savings rate missing'}

def prediction(payload):
    response=TestClient(app).post('/predict',json=payload)
    response.raise_for_status()
    return response.json()

def capacity(k, model='forest'):
    flags=top_k(PRED[f'{model}_probability'],k).astype(bool)
    selected=PRED.loc[flags]
    true=int(selected.y_true.sum())
    return {'selected':int(flags.sum()),'inactive_found':true,'precision':true/int(flags.sum()),'recall':true/int(PRED.y_true.sum())}

def fairness_at_k(k,attribute):
    flags=top_k(PRED.forest_probability,k)
    d=PRED.assign(flag=flags)
    rows=[]
    for g,x in d.groupby(attribute):
        pos=x[x.y_true==1]; neg=x[x.y_true==0]
        rows.append({'group':g,'n':len(x),'positives':len(pos),'selection_rate':x.flag.mean(),'fnr':1-pos.flag.mean() if len(pos) else np.nan,'fpr':neg.flag.mean() if len(neg) else np.nan})
    f=pd.DataFrame(rows); sel=f.selection_rate
    metrics={'dp_gap':float(sel.max()-sel.min()),'impact_ratio':float(sel.min()/sel.max()) if sel.max()>0 else None,'fnr_gap':float(f.fnr.max()-f.fnr.min()),'eo_gap':float(max(f.fnr.max()-f.fnr.min(),f.fpr.max()-f.fpr.min()))}
    # Independent Fairlearn verification when installed. No silent substitution of its outputs.
    try:
        from fairlearn.metrics import demographic_parity_difference, demographic_parity_ratio,equalized_odds_difference
    except ImportError:
        metrics['fairlearn_verified']=False
    else:
        kwargs={'sensitive_features':d[attribute]}
        checks=[demographic_parity_difference(d.y_true,flags,**kwargs),demographic_parity_ratio(d.y_true,flags,**kwargs),equalized_odds_difference(d.y_true,flags,**kwargs)]
        metrics['fairlearn_verified']=bool(np.allclose(checks,[metrics['dp_gap'],metrics['impact_ratio'],metrics['eo_gap']]))
    return f,metrics
