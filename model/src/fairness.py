import json,joblib
import numpy as np,pandas as pd
from sklearn.metrics import accuracy_score
from fairlearn.metrics import MetricFrame,selection_rate,true_positive_rate,false_positive_rate,false_negative_rate,count,demographic_parity_difference,demographic_parity_ratio,equalized_odds_difference
from fairlearn.postprocessing import ThresholdOptimizer
from src.common import ROOT,FEATURES,TARGET,SEED,top_k

def bootstrap_fnr(y,p,seed=SEED):
    rng=np.random.default_rng(seed);y=np.asarray(y);p=np.asarray(p);rates=[]
    for _ in range(400):
        ids=rng.integers(0,len(y),len(y));positive=y[ids]==1
        if positive.sum():rates.append(float((p[ids][positive]==0).mean()))
    return np.quantile(rates,[.025,.975]).tolist() if rates else [None,None]

def audit(y,p,a,mode):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=int)
    frame=MetricFrame(metrics={'n':count,'selection_rate':selection_rate,'tpr':true_positive_rate,'fpr':false_positive_rate,'fnr':false_negative_rate},y_true=y,y_pred=p,sensitive_features=np.asarray(a))
    rows=[]
    for category,row in frame.by_group.iterrows():
        take=np.asarray(a)==category;positives=int(y[take].sum());lo,hi=bootstrap_fnr(y[take],p[take]);rows.append({'group':str(category),**row.to_dict(),'positives':positives,'fnr_ci_low':lo,'fnr_ci_high':hi,'inconclusive':row['n']<30 or positives<10})
    detail=pd.DataFrame(rows)
    summary={'mode':mode,'demographic_parity_difference':float(demographic_parity_difference(y,p,sensitive_features=a)),'disparate_impact_ratio_min_max':float(demographic_parity_ratio(y,p,sensitive_features=a)),'equalized_odds_difference':float(equalized_odds_difference(y,p,sensitive_features=a)),'fnr_gap':float(detail.fnr.max()-detail.fnr.min()),'selected':int(p.sum()),'accuracy':float(accuracy_score(y,p)),'any_inconclusive':bool(detail.inconclusive.any())}
    return detail,summary

def run():
    result=json.loads((ROOT/'outputs/results.json').read_text());df=pd.read_csv(ROOT/'data/training_DEMO.csv');split=pd.read_csv(ROOT/'outputs/split_manifest.csv');auditdata=pd.read_csv(ROOT/'data/protected_audit_DEMO.csv')
    data=df.merge(split,on='household_id',validate='one_to_one').merge(auditdata,on='household_id',validate='one_to_one')
    data['sex_region']=data.sex+' / '+data.region
    val=data.loc[data.split=='validation'];test=data.loc[data.split=='test']
    # Fixed order recovers the frozen test prediction order.
    test=test.set_index('household_id').loc[result['test_ids']].reset_index()
    model=joblib.load(ROOT/f"models/{result['champion']}.joblib")
    pv=model.predict_proba(val[FEATURES])[:,1];pt=model.predict_proba(test[FEATURES])[:,1]
    details=[];summaries=[];mitigators={}
    for attr in ['sex','age_band','region','travel_cluster','sex_region']:
        # Fit on validation only, independently for each dimension; no test-label tuning.
        for mode,p,a,y in [('threshold_0.5',(pt>=.5).astype(int),test[attr],test[TARGET]),('outreach_top85',top_k(pt),test[attr],test[TARGET])]:
            detail,summary=audit(y,p,a,mode);detail['attribute']=attr;detail['mode']=mode;details.append(detail);summaries.append({'attribute':attr,**summary})
        if attr!='sex_region':
            mitigator=ThresholdOptimizer(estimator=model,constraints='equalized_odds',objective='balanced_accuracy_score',prefit=True,predict_method='predict_proba',grid_size=1000)
            mitigator.fit(val[FEATURES],val[TARGET],sensitive_features=val[attr])
            pred=mitigator.predict(test[FEATURES],sensitive_features=test[attr],random_state=SEED)
            detail,summary=audit(test[TARGET],pred,test[attr],'equalized_odds_calibrated');detail['attribute']=attr;detail['mode']='equalized_odds_calibrated';details.append(detail);summaries.append({'attribute':attr,**summary});mitigators[attr]=mitigator
    pd.concat(details,ignore_index=True).to_csv(ROOT/'outputs/fairness_groups.csv',index=False)
    pd.DataFrame(summaries).to_csv(ROOT/'outputs/fairness_summary.csv',index=False)
    joblib.dump(mitigators,ROOT/'models/diagnostic_mitigators.joblib')
    print(pd.DataFrame(summaries).to_string(index=False))
if __name__=='__main__':run()
