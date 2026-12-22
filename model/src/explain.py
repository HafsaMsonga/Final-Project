import json,joblib
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap,dice_ml
from src.common import ROOT,FEATURES,TARGET,SEED


def run():
    r=json.loads((ROOT/'outputs/results.json').read_text());df=pd.read_csv(ROOT/'data/training_DEMO.csv');split=pd.read_csv(ROOT/'outputs/split_manifest.csv')
    d=df.merge(split,on='household_id');train=d.loc[d.split=='train',FEATURES];test=d.set_index('household_id').loc[r['test_ids'],FEATURES]
    model=joblib.load(ROOT/f"models/{r['champion']}.joblib");pre=model[:-1];est=model[-1]
    bg=pre.transform(train.sample(100,random_state=SEED));Z=pre.transform(test);names=pre[0].get_feature_names_out(FEATURES).tolist()
    if r['champion']=='logistic':
        explainer=shap.LinearExplainer(est,bg);ex=explainer(Z);unit='log odds';expected=model.decision_function(test)
    else:
        explainer=shap.TreeExplainer(est,bg,model_output='probability',feature_perturbation='interventional');all_ex=explainer(Z);ex=all_ex[:,:,1];unit='probability';expected=model.predict_proba(test)[:,1]
    residual=np.max(np.abs(ex.base_values+ex.values.sum(axis=1)-expected));assert residual<1e-5
    ex.feature_names=names
    shap.plots.beeswarm(ex,max_display=10,show=False);plt.title('Global SHAP contributions ('+unit+')');plt.tight_layout();plt.savefig(ROOT/'outputs/figures/shap_summary.png',dpi=180,bbox_inches='tight');plt.close()
    importance=pd.DataFrame({'feature':names,'mean_absolute_shap':np.abs(ex.values).mean(axis=0)}).sort_values('mean_absolute_shap',ascending=False);importance.to_csv(ROOT/'outputs/shap_importance.csv',index=False)
    probability=model.predict_proba(test)[:,1];examples=[int(np.argmax(probability)),int(np.argmin(probability))];local=[]
    for rank,index in enumerate(examples):
        shap.plots.waterfall(ex[index],max_display=10,show=False);plt.title(f'Local explanation: {r["test_ids"][index]}');plt.tight_layout();plt.savefig(ROOT/f'outputs/figures/shap_local_{rank}.png',dpi=180,bbox_inches='tight');plt.close()
        local.append({'household_id':r['test_ids'][index],'probability':float(probability[index]),'base_value':float(ex.base_values[index]),'contributions':dict(zip(names,ex.values[index].tolist()))})
    np.savez_compressed(ROOT/'outputs/shap_values.npz',values=ex.values,base_values=ex.base_values,data=Z,feature_names=np.array(names))
    # Mixed raw-imputed features plus missingness indicators permit record-completion diagnostics.
    # Counterfactuals concern corrected records, not promises of behavioural effects.
    from sklearn.pipeline import Pipeline
    Ztrain=pre[0].transform(train);raw_names=pre[0].get_feature_names_out(FEATURES).tolist()
    dice_data=pd.DataFrame(Ztrain,columns=raw_names);dice_data[TARGET]=d.loc[d.split=='train',TARGET].to_numpy()
    data=dice_ml.Data(dataframe=dice_data,continuous_features=FEATURES,outcome_name=TARGET)
    adapter=Pipeline([('scale',pre[1]),('model',est)])
    dm=dice_ml.Model(model=adapter,backend='sklearn',model_type='classifier')
    dice=dice_ml.Dice(data,dm,method='random')
    index=int(np.argmax(probability));query=pd.DataFrame(pre[0].transform(test.iloc[[index]]),columns=raw_names)
    missing_day='missingindicator_days_since_activity'
    vary=FEATURES[:3]+([missing_day] if missing_day in raw_names else [])
    cf=dice.generate_counterfactuals(query,total_CFs=4,desired_class='opposite',features_to_vary=vary,permitted_range={'days_since_activity':[0,150],'attendance_90d':[0,1],'savings_frequency_90d':[0,1]},sample_size=10000,random_seed=SEED,verbose=False)
    query.to_csv(ROOT/'outputs/counterfactual_query.csv',index=False)
    candidates=cf.cf_examples_list[0].final_cfs_df.copy();verified=[]
    for _,row in candidates.iterrows():
        original={f:float(row[f]) for f in FEATURES}
        for feature in FEATURES:
            indicator='missingindicator_'+feature
            if indicator in row and float(row[indicator])>.5:original[feature]=np.nan
        actual=float(model.predict_proba(pd.DataFrame([original],columns=FEATURES))[:,1][0])
        if (actual>=.5)!=(probability[index]>=.5):
            verified.append({**row.to_dict(),'verified_pipeline_probability':actual})
    if not verified:raise ValueError('Counterfactual did not survive full-pipeline verification')
    pd.DataFrame(verified).to_csv(ROOT/'outputs/counterfactuals.csv',index=False)
    changes=[];base=model.predict_proba(test)[:,1]
    for feature,delta in [('days_since_activity',7),('attendance_90d',.1),('savings_frequency_90d',.1)]:
        altered=test.copy();altered[feature]=altered[feature]+delta
        if feature!='days_since_activity':altered[feature]=altered[feature].clip(0,1)
        pp=model.predict_proba(altered)[:,1];changes.append({'feature':feature,'perturbation':delta,'mean_abs_probability_change':float(np.abs(pp-base).mean()),'max_abs_probability_change':float(np.abs(pp-base).max()),'threshold_flip_rate':float(((pp>=.5)!=(base>=.5)).mean())})
    pd.DataFrame(changes).to_csv(ROOT/'outputs/sensitivity.csv',index=False)
    summary={'shap_units':unit,'max_additivity_error':float(residual),'local_examples':local,'counterfactual_query_probability':float(probability[index]),'counterfactuals_found':len(verified)}
    (ROOT/'outputs/explanation_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':run()
