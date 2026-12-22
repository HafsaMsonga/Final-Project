"""Local demonstration API. It has no lending or automatic outreach decision."""
import json,joblib
import numpy as np,pandas as pd
from typing import Optional
from fastapi import FastAPI
from pydantic import BaseModel,Field,ConfigDict
from src.common import ROOT,FEATURES
app=FastAPI(title='DREAMS Module 4 demonstration',version='1.0')
meta=json.loads((ROOT/'outputs/results.json').read_text())
model=joblib.load(ROOT/f"models/{meta['champion']}.joblib")
class HouseholdFeatures(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    days_since_activity: Optional[float]=Field(default=None,ge=0,le=150)
    attendance_90d: Optional[float]=Field(default=None,ge=0,le=1)
    savings_frequency_90d: Optional[float]=Field(default=None,ge=0,le=1)
    attendance_unknown: int=Field(ge=0,le=1000)
    savings_unknown: int=Field(ge=0,le=1000)
@app.get('/health')
def health():return {'status':'ok','model_version':meta['model_version'],'deployment_approved':False}
@app.post('/predict')
def predict(record:HouseholdFeatures):
    X=pd.DataFrame([record.model_dump()],columns=FEATURES).astype(float)
    probability=float(model.predict_proba(X)[:,1][0])
    return {'inactivity_probability_90d':probability,'threshold_flag':int(probability>=.5),'model_version':meta['model_version'],'model_name':meta['champion'],'purpose':'SYNTHETIC_EDUCATIONAL_DEMO','deployment_approved':False,'requires_human_review':True,'warning':'Threshold flag is not a capacity-ranked outreach decision or credit decision.'}
