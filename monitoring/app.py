import streamlit as st
import pandas as pd
from check import baseline,audit,lineage,psi
st.set_page_config(page_title='DREAMS monitoring',layout='wide')
st.title('DREAMS candidate monitoring')
st.warning('Synthetic baseline only. Candidate not approved. Never upload real beneficiary data.')
b=baseline(); m,g=audit(b)
cols=st.columns(4)
for col,label,v in zip(cols,['Test ROC-AUC','Precision at 85','Age missed-case gap','Release status'],[f"{m['auc']:.3f}",f"{m['precision_at_k']:.1%}",f"{m['age_band']['fnr_gap']*100:.1f} pp",'BLOCKED']):col.metric(label,v)
st.subheader('Baseline fairness')
st.dataframe(g[g.n>=10],hide_index=True)
st.json(lineage())
st.info('Drift status: unmeasured until a genuinely later labelled observation window exists.')
st.caption('Proposed alerts: score PSI >0.20; AUC drop >0.05; FNR gap >10 pp; small groups inconclusive. Monitoring does not approve release.')
