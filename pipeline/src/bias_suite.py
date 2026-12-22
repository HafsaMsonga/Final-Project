"""Representation and label-availability diagnostics, not predictive fairness."""
from pathlib import Path
import pandas as pd
from fairlearn.metrics import MetricFrame, count, selection_rate
from src.event_pipeline import audit

def run(root='.'):
    root=Path(root)
    df=pd.read_csv(root/'data/processed/household_features_DEMO.csv')
    audit(root,'read','feature table for restricted bias assessment')
    included=df.target_inactive_90d.notna().astype(int)
    rows=[]
    for attr in ['region','sex','age_band','travel_cluster']:
        mf=MetricFrame(metrics={'count':count,'label_availability':selection_rate},y_true=included,y_pred=included,sensitive_features=df[attr])
        for category,row in mf.by_group.iterrows():
            rows.append({'attribute':attr,'category':category,'count':int(row['count']),'label_availability':float(row['label_availability']),'low_n':bool(row['count']<30)})
    result=pd.DataFrame(rows)
    result['availability_gap']=result.groupby('attribute').label_availability.transform(lambda x:x.max()-x.min())
    result['investigate']=result.availability_gap.gt(.10)|result.low_n
    result.to_csv(root/'data/processed/fairlearn_audit_DEMO.csv',index=False)
    audit(root,'write','Fairlearn subgroup report')
    return result
if __name__=='__main__':print(run().to_string(index=False))
