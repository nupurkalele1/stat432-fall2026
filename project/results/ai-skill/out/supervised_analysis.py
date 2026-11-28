from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, precision_recall_curve, RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay)
SEED=308
paths=sorted(Path('.').glob('food_model_v2*.csv'))
if not paths: raise FileNotFoundError('Upload food_model_v2.csv')
d=pd.read_csv(paths[0]); d.date=pd.to_datetime(d.date); d=d.sort_values('date').reset_index(drop=True)
features='month dow lat lon risk facility has_history prior_n prior_f prior_fail_rate prior_conditional_rate prior_mean_viol prev_fail_rate prev_mean_viol days_since_prev recent_fail_rate'.split()
d['risk']=pd.to_numeric(d.risk.str.extract(r'Risk (\d)')[0],errors='coerce')
num=[c for c in features if c!='facility']
train=d[d.split=='train']; val=d[d.split=='val']; test=d[d.split=='test']; dev=pd.concat([train,val])
out=Path('supervised_output'); out.mkdir(exist_ok=True)
def model(name,p):
    pre=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),num),('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=200)),['facility'])])
    est=LogisticRegression(max_iter=2000,random_state=SEED,**p) if name=='Logistic Regression' else SVC(kernel='rbf',cache_size=1000,random_state=SEED,**p)
    return make_pipeline(pre,est)
def fit(name,p,frame):
    if name=='SVM' and len(frame)>10000: frame=frame.sample(10000,random_state=SEED)
    m=model(name,p); m.fit(frame[features],frame.fail); return m

def score(m,frame): return m.decision_function(frame[features])
dates=np.sort(train.date.unique()); folds=list(TimeSeriesSplit(n_splits=6).split(dates)); rows=[]; metrics=[]; preds=[]; fig,ax=plt.subplots(); fig2,ax2=plt.subplots()
for name,grid in [('Logistic Regression',{'C':[.01,.1,1,10]}),('SVM',{'C':[.1,1,10],'gamma':[.001,.01,.1]})]:
    candidates=[]
    for p in ParameterGrid(grid):
        aucs=[]
        for i,(a,b) in enumerate(folds,1):
            tr=train[train.date.isin(dates[a])]; va=train[train.date.isin(dates[b])]; m=fit(name,p,tr); auc=roc_auc_score(va.fail,score(m,va)); aucs.append(auc); rows.append(dict(model=name,params=str(p),fold=i,auc=auc)); print(name,p,i,round(auc,4),flush=True)
        candidates.append((np.mean(aucs),p))
    best_auc,p=max(candidates,key=lambda x:x[0]); print('Selected',name,p,best_auc,flush=True)
    m=fit(name,p,train); vs=score(m,val); precision,recall,thresholds=precision_recall_curve(val.fail,vs); f=np.divide(2*precision[:-1]*recall[:-1],precision[:-1]+recall[:-1],out=np.zeros_like(thresholds),where=(precision[:-1]+recall[:-1])>0); threshold=thresholds[np.argmax(f)]
    final=fit(name,p,dev); ts=score(final,test)
    for split,frame,s in [('validation',val,vs),('test',test,ts)]:
        y=frame.fail.to_numpy(); pred=(s>=threshold).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); k=int(np.ceil(.2*len(y))); top=y[np.argsort(-s,kind='stable')[:k]].mean(); metrics.append(dict(model=name,split=split,params=str(p),cv_auc=best_auc,threshold=threshold,auc=roc_auc_score(y,s),ap=average_precision_score(y,s),accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred),f1=f1_score(y,pred),tn=tn,fp=fp,fn=fn,tp=tp,top20_precision=top)); preds.append(pd.DataFrame({'model':name,'split':split,'inspection_id':frame['Inspection ID'].to_numpy(),'fail':y,'score':s,'prediction':pred}))
    RocCurveDisplay.from_predictions(test.fail,ts,name=name,ax=ax); PrecisionRecallDisplay.from_predictions(test.fail,ts,name=name,ax=ax2); cm=ConfusionMatrixDisplay.from_predictions(test.fail,ts>=threshold,labels=[0,1]); cm.figure_.savefig(out/(name.replace(' ','_')+'_confusion.png'),dpi=180,bbox_inches='tight'); plt.close(cm.figure_)
fig.savefig(out/'roc.png',dpi=180,bbox_inches='tight'); fig2.savefig(out/'pr.png',dpi=180,bbox_inches='tight'); pd.DataFrame(rows).to_csv(out/'cv_results.csv',index=False); pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False); pd.concat(preds).to_csv(out/'predictions.csv',index=False)
(out/'method.txt').write_text('Six expanding folds on distinct training dates; mean fold ROC AUC selects parameters. Median imputation with missing indicators, scaling, and facility encoding fitted within each training fit. SVM capped at 10,000 randomly sampled training rows per fit (seed 308), logistic uses all rows. Validation F1 selects decision-score threshold, transferred unchanged to final refit through 2025; score scale may shift. AP is average precision. Scores are not calibrated probabilities. Prior exposure to 2026 means retrospective evaluation, not pristine holdout. RF comparison requires same cohort and evaluation definitions; RF uses different preprocessing and full training data. No test-driven selection in this script.')
shutil.make_archive('supervised_output','zip',out); print(pd.DataFrame(metrics).to_string(index=False)); print('Created supervised_output.zip')
