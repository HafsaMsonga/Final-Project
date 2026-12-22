"""Module 2 dictionary implemented with fictional, seeded CSV events only."""
from pathlib import Path
import hashlib,json
from datetime import datetime,timezone
import numpy as np
import pandas as pd

DECISION=pd.Timestamp('2025-09-30')
END=DECISION+pd.Timedelta(days=90)
SOURCES=['households','groups','mentorship','accounts','activity','observations','capacity','savings']
FEATURES=['days_since_activity','attendance_90d','savings_frequency_90d','attendance_unknown','savings_unknown']
PII={'full_name','phone_number','email','account_number','national_id'}

def audit(root,event,asset,rows=None):
    p=Path(root)/'logs/privacy_audit.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
    record={'time_utc':datetime.now(timezone.utc).isoformat(),'actor_role':'local_pipeline_service','event':event,'asset':asset,'rows':rows}
    with p.open('a') as f:f.write(json.dumps(record)+'\n')

def generate(root='.',n=6000,seed=42):
    root=Path(root);raw=root/'data/raw';raw.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    groups=pd.DataFrame({'group_id':[f'G{i:03d}' for i in range(200)],'region':['Tabora']*120+['Katavi']*80,'route_cluster':[f'R{i%20:02d}' for i in range(200)],'remote_flag':[i%3==0 for i in range(200)]})
    g=rng.integers(0,200,n);ids=np.array([f'DEMO-{i:05d}' for i in range(n)])
    h=pd.DataFrame({'household_id':ids,'group_id':groups.group_id.iloc[g].values,'region':groups.region.iloc[g].values,'age_band':rng.choice(['18-24','25-34','35-49','50+'],n),'sex':rng.choice(['F','M'],n,p=[.63,.37]),'enrolment_date':'2025-01-01'})
    has=rng.random(n)<.68
    a=pd.DataFrame({'household_id':ids[has],'opened_date':'2025-02-01','closed_date':pd.NA})
    obs=pd.DataFrame({'household_id':ids,'observation_end':np.where(rng.random(n)<.08,'2025-11-15',END.strftime('%Y-%m-%d'))})
    obs.loc[0,'observation_end']=None
    mentor=[];activity=[];savings=[]
    for i,hid in enumerate(ids):
        for k in range(rng.integers(1,5)):
            date=DECISION+pd.Timedelta(days=int(rng.integers(-150,90)))
            recv=date+pd.Timedelta(days=int(rng.integers(0,10)))
            mentor.append([f'M{i}-{k}',hid,str(date.date()),str(recv.date()),None if rng.random()<.06 else int(rng.random()<.8)])
        if has[i]:
            for k in range(rng.integers(0,6)):
                date=DECISION+pd.Timedelta(days=int(rng.integers(-150,90)))
                activity.append([f'A{i}-{k}',hid,str(date.date()),str((date+pd.Timedelta(days=int(rng.integers(0,5)))).date()),int(rng.random()<.8)])
        for k in range(rng.integers(0,4)):
            date=DECISION-pd.Timedelta(days=int(rng.integers(1,150)))
            savings.append([f'S{i}-{k}',hid,str(date.date()),None if rng.random()<.05 else int(rng.random()<.7)])
    m=pd.DataFrame(mentor,columns=['event_id','household_id','event_date','received_at','attended'])
    act=pd.DataFrame(activity,columns=['event_id','household_id','event_date','received_at','customer_initiated'])
    sav=pd.DataFrame(savings,columns=['event_id','household_id','event_date','saved'])
    cap=pd.DataFrame({'week_start':'2025-09-29','route_cluster':[f'R{i:02d}' for i in range(20)],'visit_slots':[0 if i%7==0 else 5 for i in range(20)],'available':[i%7!=0 for i in range(20)]})
    # Controlled noise: exact duplicates are recoverable; invalid or orphan events quarantine.
    h=pd.concat([h,h.head(12)],ignore_index=True)
    m=pd.concat([m,m.head(8),pd.DataFrame([['BAD-ORPHAN','UNKNOWN','2025-08-01','2025-08-02',1],['BAD-DATE',ids[0],'not-a-date','2025-08-02',1],['BAD-BOOL',ids[1],'2025-08-01','2025-08-02',7]],columns=m.columns)],ignore_index=True)
    tables=dict(zip(SOURCES,[h,groups,m,a,act,obs,cap,sav]))
    for name,df in tables.items():
        df.to_csv(raw/f'{name}_demo.csv',index=False);audit(root,'generate_write',f'raw/{name}',len(df))
    return tables

def read_inputs(root='.'):
    result={}
    for name in SOURCES:
        p=Path(root)/f'data/raw/{name}_demo.csv'
        result[name]=pd.read_csv(p);audit(root,'read',f'raw/{name}',len(result[name]))
    return result

def transform(tables,decision=DECISION):
    t={k:v.copy() for k,v in tables.items()};quarantine=[];counts={}
    keys={'households':['household_id'],'groups':['group_id'],'mentorship':['event_id'],'accounts':['household_id'],'activity':['event_id'],'observations':['household_id'],'capacity':['week_start','route_cluster'],'savings':['event_id']}
    for name,df in t.items():
        df=df.drop(columns=[c for c in df if c.lower() in PII]);counts[name]=int(df.duplicated().sum());df=df.drop_duplicates()
        if df[keys[name]].isna().any().any() or df.duplicated(keys[name]).any():raise ValueError(f'{name}: missing/conflicting key')
        t[name]=df
    h=t['households'];g=t['groups'];a=t['accounts'];o=t['observations'];cap=t['capacity']
    if not h.group_id.isin(g.group_id).all():raise ValueError('Orphan group key')
    if not h.region.isin(['Tabora','Katavi']).all():raise ValueError('Unexpected region')
    h['enrolment_date']=pd.to_datetime(h.enrolment_date,errors='coerce')
    if h.enrolment_date.isna().any():raise ValueError('Invalid enrolment date')
    h=h.merge(g.rename(columns={'region':'group_region'}),on='group_id',validate='many_to_one')
    if not h.region.eq(h.group_region).all():raise ValueError('Household/group region conflict')
    h=h.drop(columns='group_region');h['travel_cluster']=np.where(h.remote_flag,'remote','accessible')
    for name,dates in [('accounts',['opened_date','closed_date']),('observations',['observation_end']),('capacity',['week_start'])]:
        for c in dates:t[name][c]=pd.to_datetime(t[name][c],errors='coerce')
    if not a.household_id.isin(h.household_id).all() or not o.household_id.isin(h.household_id).all():raise ValueError('Orphan account/observation key')
    if a.opened_date.isna().any() or (a.closed_date.notna() & a.closed_date.lt(a.opened_date)).any():raise ValueError('Invalid account chronology')
    if cap.week_start.isna().any() or not cap.available.isin([True,False]).all() or cap.visit_slots.isna().any() or cap.visit_slots.lt(0).any() or cap.visit_slots.mod(1).ne(0).any():raise ValueError('Invalid capacity')
    if (~cap.available & cap.visit_slots.ne(0)).any():raise ValueError('Unavailable route has nonzero slots')
    if not cap.route_cluster.isin(g.route_cluster).all():raise ValueError('Orphan route key')
    joined=h.merge(a,on='household_id',how='left',validate='one_to_one').merge(o,on='household_id',how='left',validate='one_to_one')
    eligible_account=joined.opened_date.le(decision) & (joined.closed_date.isna() | joined.closed_date.gt(decision))
    for name,flag in [('mentorship','attended'),('activity','customer_initiated'),('savings','saved')]:
        df=t[name]
        for c in ['event_date']+(['received_at'] if 'received_at' in df else []):df[c]=pd.to_datetime(df[c],errors='coerce')
        reason=pd.Series('',index=df.index)
        reason.loc[~df.household_id.isin(h.household_id)]='orphan_household'
        reason.loc[df.event_date.isna()]='invalid_event_date'
        if 'received_at' in df:reason.loc[df.received_at.isna() | df.received_at.lt(df.event_date)]='invalid_received_at'
        allowed=df[flag].isna() | df[flag].isin([0,1])
        if name=='activity':allowed=df[flag].isin([0,1])
        reason.loc[~allowed]='invalid_boolean'
        enroll=df.household_id.map(h.set_index('household_id').enrolment_date)
        reason.loc[df.event_date.lt(enroll)]='before_enrolment'
        if name=='activity':
            opened=df.household_id.map(a.set_index('household_id').opened_date)
            closed=df.household_id.map(a.set_index('household_id').closed_date)
            reason.loc[opened.isna() | df.event_date.lt(opened) | (closed.notna() & df.event_date.ge(closed))]='outside_account_lifetime'
        bad=df.loc[reason.ne('')].copy();bad['source']=name;bad['reason']=reason.loc[bad.index];quarantine.append(bad)
        t[name]=df.loc[reason.eq('')].copy()
    # Point-in-time feature creation requires both event time and received time.
    joined['decision_date']=decision;joined['has_account']=eligible_account
    m=t['mentorship'];m=m[m.event_date.ge(decision-pd.Timedelta(days=90)) & m.event_date.lt(decision) & m.received_at.le(decision)]
    s=t['savings'];s=s[s.event_date.ge(decision-pd.Timedelta(days=90)) & s.event_date.lt(decision)]
    act=t['activity'];past=act[act.event_date.lt(decision) & act.received_at.le(decision) & act.customer_initiated.eq(1)]
    joined['days_since_activity']=(decision-joined.household_id.map(past.groupby('household_id').event_date.max())).dt.days
    joined['attendance_90d']=joined.household_id.map(m.groupby('household_id').attended.mean())
    joined['savings_frequency_90d']=joined.household_id.map(s.groupby('household_id').saved.mean())
    joined['attendance_unknown']=joined.household_id.map(m.groupby('household_id').attended.apply(lambda x:x.isna().sum())).fillna(0).astype(int)
    joined['savings_unknown']=joined.household_id.map(s.groupby('household_id').saved.apply(lambda x:x.isna().sum())).fillna(0).astype(int)
    complete=joined.observation_end.ge(decision+pd.Timedelta(days=90))
    future=act[act.event_date.ge(decision) & act.event_date.lt(decision+pd.Timedelta(days=90)) & act.customer_initiated.eq(1)]
    # Extract is assumed assembled by decision+100 days, enough for generated reporting delays.
    future=future[future.received_at.le(decision+pd.Timedelta(days=100))]
    joined['target_inactive_90d']=pd.Series(pd.NA,index=joined.index,dtype='Int64')
    labelled=eligible_account & complete
    joined.loc[labelled,'target_inactive_90d']=(~joined.loc[labelled,'household_id'].isin(future.household_id)).astype(int)
    joined['target_unknown']=~complete
    q=pd.concat(quarantine,ignore_index=True)
    metrics={'raw_rows':{k:len(v) for k,v in tables.items()},'exact_duplicates_removed':counts,'quarantined_events':len(q),'unmatched_households':int(len(tables['households'].drop_duplicates())-len(joined))}
    return joined,q,cap,metrics

def checks(df):
    c={'minimum_5000':len(df)>=5000,'unique_decision_key':not df.duplicated(['household_id','decision_date']).any(),'required_keys':df.household_id.notna().all(),'no_direct_pii':not PII.intersection(df.columns),'valid_regions':df.region.isin(['Tabora','Katavi']).all(),'enrolment_required':df.enrolment_date.notna().all(),'attendance_range':df.attendance_90d.dropna().between(0,1).all(),'savings_range':df.savings_frequency_90d.dropna().between(0,1).all(),'days_since_nonnegative':df.days_since_activity.dropna().ge(0).all(),'labels_binary':df.target_inactive_90d.dropna().isin([0,1]).all(),'unknown_unlabelled':df.loc[df.target_unknown,'target_inactive_90d'].isna().all(),'no_account_unlabelled':df.loc[~df.has_account,'target_inactive_90d'].isna().all()}
    if not all(c.values()):raise ValueError(str(c))
    return {k:bool(v) for k,v in c.items()}

def run(root='.'):
    root=Path(root);tables=read_inputs(root);df,q,cap,metrics=transform(tables);quality=checks(df)
    out=root/'data/processed';out.mkdir(parents=True,exist_ok=True)
    outputs={'household_features_DEMO.csv':df,'training_DEMO.csv':df.loc[df.target_inactive_90d.notna(),['household_id','decision_date']+FEATURES+['target_inactive_90d']],'onboarding_DEMO.csv':df.loc[~df.has_account,['household_id','group_id','region','route_cluster']],'protected_audit_DEMO.csv':df[['household_id','sex','age_band','region','travel_cluster']],'quarantine_DEMO.csv':q,'capacity_DEMO.csv':cap}
    hashes={}
    for name,x in outputs.items():
        x.to_csv(out/name,index=False);audit(root,'transform_write',name,len(x));hashes[name]=hashlib.sha256((out/name).read_bytes()).hexdigest()
    manifest={'dataset_kind':'SYNTHETIC_DEMONSTRATION_ONLY','seed':42,'rows':len(df),'labelled_rows':int(df.target_inactive_90d.notna().sum()),'onboarding_rows':int((~df.has_account).sum()),'unknown_account_rows':int((df.has_account & df.target_unknown).sum()),'weekly_k':int(cap.visit_slots.sum()),'checks':quality,**metrics,'output_sha256':hashes,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'data/raw').glob('*.csv')}}
    (out/'validation_report.json').write_text(json.dumps(manifest,indent=2));audit(root,'write','validation_report.json')
    return manifest

if __name__=='__main__':generate();print(json.dumps(run(),indent=2))
