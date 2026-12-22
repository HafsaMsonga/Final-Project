"""Audit the frozen synthetic release, optionally compare a new approved labelled DEMO cohort."""
import hashlib,json,sys
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss
ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'model'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit(frame,k=85):
    d=frame.copy().reset_index(drop=True)
    flags=np.zeros(len(d),int)
    flags[np.argsort(-d.forest_probability.to_numpy(),kind='stable')[:min(k,len(d))]]=1
    d['flag']=flags
    metrics={'rows':len(d),'selected':int(flags.sum()),'inactive_found':int(d.loc[d.flag==1,'y_true'].sum()),'auc':float(roc_auc_score(d.y_true,d.forest_probability)),'brier':float(brier_score_loss(d.y_true,d.forest_probability)),'precision_at_k':float(d.loc[d.flag==1,'y_true'].mean()),'prevalence':float(d.y_true.mean())}
    groups=[]
    for attr in ['sex','age_band','region','travel_cluster']:
        sub=[]
        for name,g in d.groupby(attr):
            pos=g[g.y_true==1]; neg=g[g.y_true==0]
            sub.append({'attribute':attr,'group':str(name),'n':len(g),'positive_n':len(pos),'negative_n':len(neg),'selection':float(g.flag.mean()),'fnr':float(1-pos.flag.mean()) if len(pos) else None,'fpr':float(neg.flag.mean()) if len(neg) else None})
        f=pd.DataFrame(sub)
        inconclusive=bool((f.n<30).any() or (f.positive_n<10).any() or (f.negative_n<10).any())
        a=float(f.fnr.max()-f.fnr.min()) if f.fnr.notna().all() else None
        dp=float(f.selection.max()-f.selection.min())
        eo=float(max(a, f.fpr.max()-f.fpr.min())) if a is not None and f.fpr.notna().all() else None
        ratio=float(f.selection.min()/f.selection.max()) if f.selection.max()>0 else None
        metrics[attr]={'fnr_gap':a,'dp_gap':dp,'eo_gap':eo,'di_ratio':ratio,'inconclusive':inconclusive,'review':bool(inconclusive or (a is not None and a>.10))}
        groups += sub
    metrics['deployment_approved']=False
    return metrics,pd.DataFrame(groups)
def baseline():
    return pd.read_csv(MODEL/'outputs/test_predictions.csv').merge(pd.read_csv(MODEL/'data/protected_audit_DEMO.csv'),on='household_id',validate='one_to_one',sort=False)
def lineage():
    manifest=json.loads((MODEL/'data/module3_manifest.json').read_text())
    paths=[ROOT/'pipeline/data/processed/training_DEMO.csv', MODEL/'data/training_DEMO.csv',ROOT/'dashboard/data/training_DEMO.csv']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
    models=[MODEL/'models/forest.joblib',ROOT/'dashboard/models/forest.joblib']
    mh={str(p.relative_to(ROOT)):sha(p) for p in models}
    return {'training_hashes':hashes,'model_hashes':mh,'training_matches_manifest':all(h==manifest['output_sha256']['training_DEMO.csv'] for h in hashes.values()),'model_identical':len(set(mh.values()))==1}
def psi(reference,current):
    # Baseline quantile boundaries, with tiny smoothing for empty bins.
    edges=np.unique(np.quantile(reference,np.linspace(0,1,11)))
    if len(edges)<2:return None
    edges[0],edges[-1]=-np.inf,np.inf
    a=np.histogram(reference,bins=edges)[0]+.5;b=np.histogram(current,bins=edges)[0]+.5
    a=a/a.sum();b=b/b.sum()
    return float(np.sum((b-a)*np.log(b/a)))
def main():
    b=baseline(); metrics,groups=audit(b)
    result={'dataset':'archived synthetic holdout only','baseline':metrics,'lineage':lineage(),'current_cohort':None,'drift_status':'NOT MEASURED: no later labelled cohort'}
    if len(sys.argv)>1:
        p=Path(sys.argv[1]); c=pd.read_csv(p)
        if not c.household_id.astype(str).str.startswith('DEMO-').all():raise ValueError('Public demo accepts fictional DEMO rows only')
        if c.household_id.duplicated().any():raise ValueError('Duplicate household IDs')
        if not c.y_true.isin([0,1]).all() or not c.forest_probability.between(0,1).all():raise ValueError('Invalid labels/scores')
        current,cg=audit(c); drift=psi(b.forest_probability,c.forest_probability)
        result.update(current_cohort=current,score_psi=drift,auc_drop=metrics['auc']-current['auc'],drift_status='REVIEW' if drift is None or drift>.2 or metrics['auc']-current['auc']>.05 or any(current[x]['review'] for x in ['sex','age_band','region','travel_cluster']) else 'WITHIN PROPOSED GATES (not approval)')
        cg.to_csv(ROOT/'monitoring/current_groups.csv',index=False)
    (ROOT/'monitoring/baseline_groups.csv').write_text(groups.to_csv(index=False))
    (ROOT/'monitoring/status.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
