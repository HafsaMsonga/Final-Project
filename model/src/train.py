"""Run MLflow from before the first experiment; never tune on final test outcomes."""
import os,json,hashlib,platform
os.environ['MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR']='false'
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd,numpy as np,joblib,mlflow,mlflow.sklearn
from mlflow.tracking import MlflowClient
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split,StratifiedKFold,ParameterGrid
from src.common import ROOT,FEATURES,TARGET,K,SEED,p_at_k,evaluate


def make_model(kind,params):
    est=LogisticRegression(max_iter=2000,random_state=SEED,**params) if kind=='logistic' else RandomForestClassifier(n_estimators=200,n_jobs=2,random_state=SEED,**params)
    return Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler()),('model',est)])

def log_metrics(m,prefix=''):
    mlflow.log_metrics({prefix+k:float(v) for k,v in m.items() if np.isscalar(v)})

def run():
    df=pd.read_csv(ROOT/'data/training_DEMO.csv')
    actual=hashlib.sha256((ROOT/'data/training_DEMO.csv').read_bytes()).hexdigest()
    expected=json.loads((ROOT/'data/module3_manifest.json').read_text())['output_sha256']['training_DEMO.csv']
    assert actual==expected,'Module 3 data hash mismatch'
    assert df.household_id.is_unique and len(df)==3715 and df[TARGET].notna().all()
    X=df[FEATURES];y=df[TARGET].astype(int)
    trainval,test=train_test_split(np.arange(len(df)),test_size=.2,stratify=y,random_state=SEED)
    train,val=train_test_split(trainval,test_size=.25,stratify=y.iloc[trainval],random_state=SEED)
    assert not set(train)&set(val) and not set(train)&set(test) and not set(val)&set(test)
    split=pd.DataFrame({'household_id':df.household_id,'split':'train'});split.loc[val,'split']='validation';split.loc[test,'split']='test';split.to_csv(ROOT/'outputs/split_manifest.csv',index=False)
    mlflow.set_tracking_uri('sqlite:///'+str(ROOT/'mlflow.db'))
    exp=MlflowClient().get_experiment_by_name('DREAMS_Module4')
    eid=exp.experiment_id if exp else MlflowClient().create_experiment('DREAMS_Module4',artifact_location=(ROOT/'mlartifacts').as_uri())
    mlflow.set_experiment(experiment_id=eid)
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
    records=[];fitted={};validation={};runids={}
    # Baseline is logged before fitted candidate experiments.
    with mlflow.start_run(run_name='baseline_majority') as r:
        mlflow.log_params({'algorithm':'DummyClassifier','strategy':'most_frequent','data_sha256':actual,'seed':SEED})
        base=DummyClassifier(strategy='most_frequent').fit(X.iloc[train],y.iloc[train])
        log_metrics(evaluate(y.iloc[val],base.predict_proba(X.iloc[val])[:,1]),'validation_')
        mlflow.sklearn.log_model(base,name='model',serialization_format='cloudpickle',input_example=X.iloc[train].head(2))
        fitted['majority']=base
    grids={'logistic':{'C':[.1,1,10],'class_weight':[None,'balanced']},'forest':{'max_depth':[3,6],'min_samples_leaf':[10,30],'class_weight':[None]}}
    for kind,grid in grids.items():
        choices=[]
        for number,params in enumerate(ParameterGrid(grid)):
            with mlflow.start_run(run_name=f'{kind}_cv_{number}') as r:
                mlflow.log_params({'algorithm':kind,**{k:str(v) for k,v in params.items()},'data_sha256':actual,'seed':SEED,'folds':3,'selection_metric':'mean_cv_precision_at_85','train_rows':len(train),'split_protocol':'stratified_household_60_20_20'})
                model=make_model(kind,params);folds=[]
                for fold,(a,b) in enumerate(cv.split(X.iloc[train],y.iloc[train])):
                    m=clone(model).fit(X.iloc[train[a]],y.iloc[train[a]])
                    metrics=evaluate(y.iloc[train[b]],m.predict_proba(X.iloc[train[b]])[:,1]);folds.append(metrics)
                    mlflow.log_metrics({'fold_precision_at_85':metrics['precision_at_85'],'fold_roc_auc':metrics['roc_auc']},step=fold)
                means={key:float(np.mean([f[key] for f in folds])) for key in folds[0] if key!='confusion'}
                log_metrics(means,'cv_');model.fit(X.iloc[train],y.iloc[train]);mlflow.sklearn.log_model(model,name='model',serialization_format='cloudpickle',input_example=X.iloc[train].head(2))
                row={'algorithm':kind,'candidate':number,'params':params,'run_id':r.info.run_id,**means};records.append(row);choices.append((means['precision_at_85'],means['roc_auc'],params))
        _,_,bestparams=max(choices,key=lambda x:(x[0],x[1]))
        model=make_model(kind,bestparams).fit(X.iloc[train],y.iloc[train]);fitted[kind]=model
        with mlflow.start_run(run_name=f'{kind}_validation_frozen') as r:
            mlflow.log_params({'algorithm':kind,**{k:str(v) for k,v in bestparams.items()},'data_sha256':actual,'threshold':.5,'training_rows':len(train),'validation_rows':len(val)})
            metrics=evaluate(y.iloc[val],model.predict_proba(X.iloc[val])[:,1]);validation[kind]=metrics;log_metrics(metrics,'validation_')
            info=mlflow.sklearn.log_model(model,name='model',serialization_format='cloudpickle',input_example=X.iloc[train].head(2),signature=infer_signature(X.iloc[train].head(),model.predict(X.iloc[train].head())))
            runids[kind]={'run_id':r.info.run_id,'model_uri':info.model_uri,'params':bestparams}
    winner=max(validation,key=lambda k:(validation[k]['precision_at_85'],validation[k]['roc_auc']))
    # Frozen champion recorded before first final-test evaluation.
    selection={'champion':winner,'selected_on':'validation precision@85, ROC-AUC tie-break','selection_time_utc':datetime.now(timezone.utc).isoformat(),'validation':validation,'params':runids[winner]['params']}
    (ROOT/'outputs/model_selection.json').write_text(json.dumps(selection,indent=2))
    metrics={};pred=df.iloc[test][['household_id']].copy();pred['y_true']=y.iloc[test].to_numpy()
    for kind,model in fitted.items():
        probability=model.predict_proba(X.iloc[test])[:,1];metrics[kind]=evaluate(y.iloc[test],probability);pred[kind+'_probability']=probability
    with mlflow.start_run(run_name='frozen_test_evaluation') as r:
        mlflow.log_params({'frozen_champion':winner,'test_rows':len(test),'data_sha256':actual})
        for kind,m in metrics.items():log_metrics(m,kind+'_test_')
        mlflow.log_dict(metrics,'test_metrics.json')
    client=MlflowClient();registered=mlflow.register_model(runids[winner]['model_uri'],'DREAMS_Inactivity_Demo')
    client.set_registered_model_alias('DREAMS_Inactivity_Demo','candidate',registered.version)
    client.set_model_version_tag('DREAMS_Inactivity_Demo',registered.version,'approval','NOT_FOR_DEPLOYMENT')
    stage='evaluation'
    try:
        client.transition_model_version_stage('DREAMS_Inactivity_Demo',registered.version,'Staging');stage='Staging'
    except Exception:client.set_model_version_tag('DREAMS_Inactivity_Demo',registered.version,'lifecycle_stage','evaluation')
    for name,model in fitted.items():joblib.dump(model,ROOT/f'models/{name}.joblib')
    pd.DataFrame(records).to_json(ROOT/'outputs/cv_results.json',orient='records',indent=2)
    pred.to_csv(ROOT/'outputs/test_predictions.csv',index=False)
    summary={'seed':SEED,'data_sha256':actual,'rows':len(df),'train':len(train),'validation_rows':len(val),'test':len(test),'single_decision_date':df.decision_date.unique().tolist(),'target_prevalence':float(y.mean()),'feature_missingness':X.isna().sum().to_dict(),'champion':winner,'models':metrics,'validation':validation,'params':{k:v['params'] for k,v in runids.items()},'experiment_id':eid,'model_version':registered.version,'registry_stage':stage,'alias':'candidate','run_ids':runids,'original_root':str(ROOT),'test_ids':df.iloc[test].household_id.tolist()}
    (ROOT/'outputs/results.json').write_text(json.dumps(summary,indent=2))
    MlflowClient().search_runs([eid])
    runs=mlflow.search_runs(experiment_ids=[eid]);runs.to_csv(ROOT/'outputs/mlflow_runs.csv',index=False)
    print(json.dumps({k:summary[k] for k in ['champion','train','validation','test','models']},indent=2))
if __name__=='__main__':run()
