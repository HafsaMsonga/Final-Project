import streamlit as st
import plotly.express as px
import pandas as pd
from dashboard_core import *
st.set_page_config(page_title='DREAMS | Stakeholder insights',layout='wide')
st.title('DREAMS | Stakeholder insights')
st.caption('BAN6800 · Module 5 · CRDB Bank Foundation · Tabora & Katavi')
st.warning('Educational synthetic data only. No real beneficiary records. Not approved for deployment, lending or automatic outreach.')
t1,t2,t3,t4,t5=st.tabs(['Model results','What-if / API','Ethical compliance','Explanations','Route feasibility'])
with t1:
    st.subheader('How many inactive households appear in a limited list?')
    k=st.slider('Illustrative list size (held-out sample, not real route capacity)',20,200,85)
    v=capacity(k); cols=st.columns(4)
    for c,label,val in zip(cols,['Selected','Inactive found','Precision in list','Share of all inactive found'],[v['selected'],v['inactive_found'],f"{v['precision']:.1%}",f"{v['recall']:.1%}"]): c.metric(label,val)
    a=pd.DataFrame([{'Model':m,'Precision':capacity(k,m)['precision']} for m in ['majority','logistic','forest']]); st.plotly_chart(px.bar(a,x='Model',y='Precision',range_y=[0,1],text_auto='.1%'),use_container_width=True)
    st.caption('743 held-out fictional households; 365 inactive. Ties retain archived test order. A top-k list is different from a 0.50 score flag.')
    st.write('At the fixed 0.50 threshold: 157 inactive correctly flagged, 208 missed, 91 active incorrectly flagged, 287 active correctly not flagged. AUC 0.609 (95% bootstrap interval 0.568–0.648).')
    region=st.selectbox('Explore archived scores by region',['All','Tabora','Katavi']); sub=PRED if region=='All' else PRED[PRED.region==region]
    st.plotly_chart(px.histogram(sub,x='forest_probability',color=sub.y_true.map({0:'Active',1:'Inactive'}),barmode='overlay',nbins=20,labels={'forest_probability':'Predicted score','color':'Observed synthetic outcome'}),use_container_width=True)
with t2:
    st.subheader('What changes the score?')
    st.caption('Change a fictional input record. This uses the original Module 4 FastAPI /predict route via an in-process HTTP test client; it is not a separate public API deployment.')
    missing=st.checkbox('No recorded activity date',True); days=st.slider('Days since recorded activity',0,150,52,disabled=missing)
    attendance_missing=st.checkbox('Attendance rate missing',False); attendance=st.slider('Attendance rate',0.,1.,0.,.1,disabled=attendance_missing)
    savings_missing=st.checkbox('Savings rate missing',False); savings=st.slider('Savings frequency',0.,1.,1.,.1,disabled=savings_missing)
    au=st.number_input('Unknown attendance records',0,1000,0); su=st.number_input('Unknown savings records',0,1000,0)
    payload={'days_since_activity':None if missing else days,'attendance_90d':None if attendance_missing else attendance,'savings_frequency_90d':None if savings_missing else savings,'attendance_unknown':int(au),'savings_unknown':int(su)}
    r=prediction(payload); base=EXPLAIN['local_examples'][0]['probability']; p=r['inactivity_probability_90d']
    st.metric('Model score (not a real-world probability)',f'{p:.1%}',f'{(p-base)*100:+.1f} pp vs example A'); st.json(r)
    st.info('This is a sensitivity comparison, not evidence that changing behaviour or records causes a different outcome. Missing records are not zero activity.')
with t3:
    st.subheader('Ethical compliance | gaps in missed inactivity')
    attr=st.selectbox('Audit dimension',['age_band','sex','region','travel_cluster','sex_region'])
    mode=st.radio('Decision policy',['outreach_top85','threshold_0.5','equalized_odds_calibrated','custom top-k'],horizontal=True)
    if mode=='custom top-k':
        k2=st.slider('Audit list size',20,200,85); g,m=fairness_at_k(k2,attr); st.write(m); gap=m['fnr_gap']
    else:
        g=GROUPS[(GROUPS.attribute==attr)&(GROUPS['mode']==mode)]; s=SUMMARY[(SUMMARY.attribute==attr)&(SUMMARY['mode']==mode)]
        if s.empty: st.warning('No archived mitigation run for this intersection.'); gap=None
        else:
            row=s.iloc[0]; gap=row.fnr_gap; c=st.columns(4)
            for col,label,val in zip(c,['Missed-case gap','Selection rate gap','Selection ratio','Equalized odds gap'],[gap,row.demographic_parity_difference,row.disparate_impact_ratio_min_max,row.equalized_odds_difference]): col.metric(label,f'{val:.1%}')
    if gap is not None:
        st.write('Investigation threshold: 10 percentage points for the missed-case gap. '+('Threshold exceeded.' if gap>.10 else 'Not exceeded on this measure alone; not a fairness certification.'))
    if not g.empty:
        st.plotly_chart(px.bar(g,x='group',y='fnr',range_y=[0,1],text_auto='.1%',labels={'fnr':'Share of inactive cases missed'}),use_container_width=True); st.dataframe(g,use_container_width=True)
    st.caption('Archived Module 4 fairness results; mitigation used a separate diagnostic policy, not the 85-slot limit. Custom mode recalculates subgroup rates and independently checks Fairlearn metrics if installed. Small or empty groups require caution.')
with t4:
    st.subheader('What drives predictions?'); imp=pd.read_csv(OUT/'shap_importance.csv'); imp['label']=imp.feature.map(FEATURE_LABELS)
    st.plotly_chart(px.bar(imp.sort_values('mean_absolute_shap'),x='mean_absolute_shap',y='label',orientation='h',labels={'mean_absolute_shap':'Mean absolute score contribution','label':''}),use_container_width=True)
    for e in EXPLAIN['local_examples']:
        st.write(f"{e['household_id']} · score {e['probability']:.1%} · reference {e['base_value']:.1%}")
        d=pd.DataFrame([{'Feature':FEATURE_LABELS[k],'Contribution (pp)':100*v} for k,v in e['contributions'].items()]); st.plotly_chart(px.bar(d,x='Contribution (pp)',y='Feature',orientation='h'),use_container_width=True)
    st.caption('SHAP explains the fitted model, not causal effects. Sources: archived Module 4 SHAP outputs; Lundberg & Lee (2017).')


with t5:
    from route_planner import inputs,assign,audit_age
    st.subheader('Can the ranked list be reached with available mentor slots?')
    st.caption('Illustrative planning week 29 September 2025; frozen synthetic holdout. Compare identical available capacity, not actual programme visits.')
    data,cap=inputs()
    extra=st.multiselect('Hypothetical additional route closures',cap.loc[cap.available,'route_cluster'].tolist(),default=[])
    s,by_route,selected=assign(data,cap,extra)
    age_gap=audit_age(data,selected)
    cols=st.columns(4)
    gp='—' if s['global_precision'] is None else f"{s['global_precision']:.1%}"
    rp='—' if s['route_precision'] is None else f"{s['route_precision']:.1%}"
    for col,label,value in zip(cols,['Available slots','Global ranking overbooked','Route-aware overbooked','Closed-route cohort'],[s['total_slots'],s['global_overbooked'],s['route_overbooked'],s['closed_route_cohort_n']]):col.metric(label,value)
    st.plotly_chart(px.bar(by_route,x='route_cluster',y=['visit_slots','global_selected','route_selected'],barmode='group',labels={'value':'Illustrative visits','route_cluster':'Route','variable':'Series'}),use_container_width=True)
    st.write(f"Archived outcome precision: global list **{gp}**; route-constrained list **{rp}**. Route-constrained age missed-case gap: **{age_gap:.1%}**." if age_gap is not None else f"Archived outcome precision: global {gp}; route-aware {rp}. Age gap inconclusive.")
    st.warning('No policy is approved. Do not use the held-out outcomes to choose closures, tune capacity, or promote the model. The route exercise demonstrates feasibility, not fairness or impact.')
    st.dataframe(by_route,hide_index=True,use_container_width=True)
    st.info('M&E response: verify missing records; contact closed routes via an approved alternative or rebook; record decisions and follow-up coverage rather than treating unvisited households as low need.')
