import json
import pandas as pd,numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay,ConfusionMatrixDisplay,roc_auc_score
from sklearn.calibration import CalibrationDisplay
from src.common import ROOT,SEED
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def run():
 r=json.loads((ROOT/'outputs/results.json').read_text());p=pd.read_csv(ROOT/'outputs/test_predictions.csv');figdir=ROOT/'outputs/figures'
 fig,ax=plt.subplots(figsize=(6.4,4.2))
 for kind in ['majority','logistic','forest']:RocCurveDisplay.from_predictions(p.y_true,p[kind+'_probability'],name=kind,ax=ax)
 ax.plot([0,1],[0,1],ls='--',color='#777777');ax.set_title('Figure 1  Untouched test set ROC curves');fig.tight_layout();fig.savefig(figdir/'roc.png',dpi=170);plt.close(fig)
 fig,ax=plt.subplots(figsize=(5.5,4.1));ConfusionMatrixDisplay(np.array(r['models'][r['champion']]['confusion']),display_labels=['Active','Inactive']).plot(ax=ax,colorbar=False,cmap='Blues');ax.set_title('Figure 2  Random forest at threshold 0.5');fig.tight_layout();fig.savefig(figdir/'confusion.png',dpi=170);plt.close(fig)
 fig,ax=plt.subplots(figsize=(6.1,4.1))
 for kind in ['logistic','forest']:CalibrationDisplay.from_predictions(p.y_true,p[kind+'_probability'],n_bins=5,strategy='quantile',name=kind,ax=ax)
 ax.set_title('Calibration with five quantile bins');fig.tight_layout();fig.savefig(figdir/'calibration.png',dpi=170);plt.close(fig)
 f=pd.read_csv(ROOT/'outputs/fairness_summary.csv');f=f[f['mode']=='outreach_top85']
 fig,ax=plt.subplots(figsize=(6.2,3.4));ax.barh(f.attribute,f.fnr_gap*100,color='#127d74');ax.axvline(10,color='#b21e3a',ls='--',label='Review threshold: 10 pp');ax.set_xlabel('Maximum minus minimum FNR (percentage points)');ax.set_title('Figure 5  Fairness of the capacity limited list');ax.legend(loc='lower right');fig.tight_layout();fig.savefig(figdir/'fairness.png',dpi=170);plt.close(fig)
 rng=np.random.default_rng(SEED);scores=[]
 for _ in range(600):
  ids=rng.integers(0,len(p),len(p));scores.append(roc_auc_score(p.y_true.iloc[ids],p[r['champion']+'_probability'].iloc[ids]))
 (ROOT/'outputs/uncertainty.json').write_text(json.dumps({'test_auc_bootstrap_95ci':np.quantile(scores,[.025,.975]).tolist(),'bootstrap_repetitions':600},indent=2))
if __name__=='__main__':run()
