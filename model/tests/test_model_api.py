import json,joblib
import numpy as np,pandas as pd
from fastapi.testclient import TestClient
from src.api import app,model
from src.common import ROOT,FEATURES,top_k
client=TestClient(app)
payload={'days_since_activity':20,'attendance_90d':.5,'savings_frequency_90d':.5,'attendance_unknown':0,'savings_unknown':0}
def test_valid_prediction_matches_serialized_model():
    response=client.post('/predict',json=payload)
    assert response.status_code==200
    expected=model.predict_proba(pd.DataFrame([payload],columns=FEATURES))[:,1][0]
    assert abs(response.json()['inactivity_probability_90d']-expected)<1e-12
    assert response.json()['deployment_approved'] is False

def test_missing_features_imputed():
    data={**payload,'attendance_90d':None,'savings_frequency_90d':None,'days_since_activity':None}
    response=client.post('/predict',json=data)
    assert response.status_code==200 and 0<=response.json()['inactivity_probability_90d']<=1

def test_invalid_rate_rejected():assert client.post('/predict',json={**payload,'attendance_90d':1.2}).status_code==422

def test_protected_attribute_rejected():assert client.post('/predict',json={**payload,'sex':'F'}).status_code==422

def test_negative_count_rejected():assert client.post('/predict',json={**payload,'attendance_unknown':-1}).status_code==422

def test_split_disjoint_and_complete():
    s=pd.read_csv(ROOT/'outputs/split_manifest.csv')
    assert s.household_id.is_unique and len(s)==3715
    assert s.split.value_counts().to_dict()=={'train':2229,'validation':743,'test':743}

def test_data_hash_unchanged():
    import hashlib
    r=json.loads((ROOT/'outputs/results.json').read_text())
    assert r['data_sha256']==hashlib.sha256((ROOT/'data/training_DEMO.csv').read_bytes()).hexdigest()

def test_top_k_capacity_and_determinism():
    p=np.ones(100)
    assert top_k(p,85).sum()==85 and np.array_equal(top_k(p,85),top_k(p,85))
