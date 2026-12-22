"""Run with python api_demo.py; optionally pass --url http://127.0.0.1:8000."""
import argparse,json,httpx
from dashboard_core import prediction
p=argparse.ArgumentParser(); p.add_argument('--url'); a=p.parse_args()
base={'days_since_activity':None,'attendance_90d':0,'savings_frequency_90d':1,'attendance_unknown':0,'savings_unknown':0}
for label,payload in [('Example A',base),('Example B',dict(base,days_since_activity=149,attendance_90d=1,savings_frequency_90d=0)),('What-if: verified activity 52 days ago',dict(base,days_since_activity=52))]:
    if a.url:
        r=httpx.post(a.url.rstrip('/')+'/predict',json=payload); r.raise_for_status(); result=r.json()
    else: result=prediction(payload)
    print(json.dumps({'scenario':label,'input':payload,'response':result},indent=2))
