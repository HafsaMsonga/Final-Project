"""Synthetic route-capacity audit. A decision-support demonstration, never authorisation."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent

def inputs():
    # Use the exact original held-out predictions; outcomes are retained only to evaluate
    # the already-defined rule. No protected field enters the route ranking.
    pred=pd.read_csv(ROOT/'dashboard/outputs/test_predictions.csv',usecols=['household_id','forest_probability','y_true'])
    route=pd.read_csv(ROOT/'pipeline/data/processed/household_features_DEMO.csv',usecols=['household_id','route_cluster'])
    cap=pd.read_csv(ROOT/'pipeline/data/processed/capacity_DEMO.csv')
    assert pred.household_id.str.startswith('DEMO-').all() and pred.household_id.is_unique
    assert route.household_id.is_unique and cap.route_cluster.is_unique
    if cap.week_start.nunique()!=1 or (cap.visit_slots<0).any() or (~cap.available & (cap.visit_slots!=0)).any():
        raise ValueError('Invalid weekly route capacity')
    data=pred.merge(route,on='household_id',how='left',validate='one_to_one',sort=False)
    if data.route_cluster.isna().any() or not set(data.route_cluster)<=set(cap.route_cluster):
        raise ValueError('Unmatched route')
    if not data.forest_probability.between(0,1).all() or not data.y_true.isin([0,1]).all():
        raise ValueError('Invalid score or synthetic outcome')
    return data,cap

def assign(data,cap,extra_closed=()):
    """Select with scores and routes alone; evaluate labels afterwards."""
    cap=cap.copy()
    if set(extra_closed)-set(cap.route_cluster):
        raise ValueError('Unknown route')
    cap.loc[cap.route_cluster.isin(extra_closed),['visit_slots','available']]=[0,False]
    cap['visit_slots']=cap.visit_slots.astype(int)
    limit=int(cap.visit_slots.sum())
    # Stable order retains archive's tie convention.
    ranks=data[['household_id','route_cluster','forest_probability']].sort_values('forest_probability',ascending=False,kind='stable')
    global_list=ranks.head(limit)
    local_list=ranks.merge(cap[['route_cluster','visit_slots']],on='route_cluster',validate='many_to_one',sort=False)
    local_list=local_list[local_list.groupby('route_cluster',sort=False).cumcount()<local_list.visit_slots]
    routes=cap[['route_cluster','visit_slots','available']].copy()
    def counts(frame):return frame.groupby('route_cluster').size()
    routes['cohort_n']=routes.route_cluster.map(counts(data)).fillna(0).astype(int)
    routes['global_selected']=routes.route_cluster.map(counts(global_list)).fillna(0).astype(int)
    routes['route_selected']=routes.route_cluster.map(counts(local_list)).fillna(0).astype(int)
    routes['overbooked']=(routes.global_selected-routes.visit_slots).clip(lower=0)
    routes['unused']=(routes.visit_slots-routes.route_selected).clip(lower=0)
    assert (routes.route_selected<=routes.visit_slots).all()
    # Outcome metrics evaluated after selection; never select or change the route policy based on them.
    labels=data.set_index('household_id').y_true
    global_hits=int(labels.reindex(global_list.household_id).sum())
    local_hits=int(labels.reindex(local_list.household_id).sum())
    def precision(n,hit): return hit/n if n else None
    blocked=set(routes.loc[~routes.available,'route_cluster'])
    global_blocked=int(global_list.route_cluster.isin(blocked).sum())
    summary={'week_start':str(cap.week_start.iloc[0]),'cohort_n':int(len(data)),'route_count':int(len(routes)),
             'closed_route_count':int(len(blocked)),'closed_route_cohort_n':int(data.route_cluster.isin(blocked).sum()),
             'total_slots':limit,'global_selected':int(len(global_list)),'global_inactive':global_hits,
             'global_precision':precision(len(global_list),global_hits),'global_overbooked':int(routes.overbooked.sum()),
             'global_closed_route_selected':global_blocked,'route_selected':int(len(local_list)),
             'route_inactive':local_hits,'route_precision':precision(len(local_list),local_hits),
             'route_overbooked':int((routes.route_selected-routes.visit_slots).clip(lower=0).sum()),
             'route_unused':int(routes.unused.sum()),'deployment_approved':False,
             'note':'Retrospective, synthetic held-out feasibility illustration; not new validation, impact evidence or a selected operational policy.'}
    return summary,routes,local_list

def audit_age(data,selected):
    # Age is used only for evaluation after the route plan has been made.
    protected=pd.read_csv(ROOT/'dashboard/data/protected_audit_DEMO.csv',usecols=['household_id','age_band'])
    d=data[['household_id','y_true']].merge(protected,on='household_id',validate='one_to_one',how='left')
    if d.age_band.isna().any(): raise ValueError('Missing audit group')
    d['selected']=d.household_id.isin(selected.household_id)
    g=d[d.y_true==1].groupby('age_band').selected.agg(positive_n='count',selected_inactive='sum',tpr='mean')
    if (g.positive_n<10).any(): return None
    return float(g.tpr.max()-g.tpr.min())

def run():
    d,c=inputs(); s,r,selected=assign(d,c)
    s['route_age_fnr_gap']=audit_age(d,selected)
    out=ROOT/'dashboard/outputs'
    (out/'route_feasibility.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n')
    r.to_csv(out/'route_feasibility_by_route.csv',index=False)
    print(json.dumps(s,indent=2))
if __name__=='__main__':run()
