"""Locked temporal evaluation. Run alongside food_model_v2.csv and models_v2.py."""
from models_v2 import CATS, NUMS, SEED
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_recall_curve, roc_curve, accuracy_score, precision_score, recall_score, f1_score, brier_score_loss, confusion_matrix)
from sklearn.inspection import permutation_importance
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'final_eval_output'
OUT.mkdir(exist_ok=True)

def build(name, include):
    cats=[c for c in CATS if include or c!='insp_type']
    pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',min_frequency=20),cats),('num',make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),NUMS)])
    estimator={'Logistic':LogisticRegression(C=1 if include else .1,max_iter=2000,random_state=SEED),'Random Forest':RandomForestClassifier(n_estimators=300,min_samples_leaf=30,max_features='sqrt',n_jobs=2,random_state=SEED),'SVM':SVC(C=1 if include else 10,gamma=.01,cache_size=512,random_state=SEED)}[name]
    return make_pipeline(pre,estimator),cats+NUMS

def fit(name,include,d):
    model,cols=build(name,include)
    if name=='SVM':
        a=np.sort(np.random.default_rng(SEED).choice(len(d),min(10000,len(d)),replace=False)); d=d.iloc[a]
    model.fit(d[cols],d.fail)
    return model,cols,len(d)

def scores(model,cols,d,name):
    return model.decision_function(d[cols]) if name=='SVM' else model.predict_proba(d[cols])[:,1]

def threshold(y,s):
    p,r,t=precision_recall_curve(y,s)
    f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-15)
    return float(t[np.argmax(f)])

def metrics(y,s,t,prob):
    pred=s>=t; tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel(); k=max(1,int(.2*len(y)))
    return dict(auc=roc_auc_score(y,s),average_precision=average_precision_score(y,s),accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),brier=brier_score_loss(y,s) if prob else np.nan,precision_top20=np.asarray(y)[np.argsort(-s,kind='stable')[:k]].mean(),tn=tn,fp=fp,fn=fn,tp=tp)

def main():
    m=pd.read_csv(ROOT/'food_model_v2.csv',parse_dates=['date'],dtype={'month':str,'dow':str}).sort_values(['date','Inspection ID']).reset_index(drop=True)
    tr,va,te=[m[m.split.eq(s)].reset_index(drop=True) for s in ['train','val','test']]
    assert tr.date.min()>=pd.Timestamp('2022-03-01') and tr.date.max()<pd.Timestamp('2025-01-01')
    assert va.date.dt.year.eq(2025).all() and te.date.dt.year.eq(2026).all()
    assert all(len(d)>0 and set(d.fail)=={0,1} for d in [tr,va,te])
    dev=pd.concat([tr,va],ignore_index=True); rows=[]; predictions=[]
    print('Split counts:',len(tr),len(va),len(te),flush=True)
    for include in [False,True]:
        scope='with_type' if include else 'without_type'; curves=[]
        for name in ['Logistic','Random Forest','SVM']:
            print(scope,name,flush=True)
            model,cols,n=fit(name,include,tr); v=scores(model,cols,va,name); t=threshold(va.fail,v)
            model,cols,n=fit(name,include,dev); s=scores(model,cols,te,name)
            rows.append(dict(scope=scope,model=name,training_n=n,test_n=len(te),base_rate=te.fail.mean(),threshold=t,validation_auc=roc_auc_score(va.fail,v),**metrics(te.fail,s,t,name!='SVM')))
            curves.append((name,s)); predictions.append(pd.DataFrame({'inspection_id':te['Inspection ID'],'scope':scope,'model':name,'actual':te.fail,'score':s,'predicted':(s>=t).astype(int)}))
            if name=='Random Forest' and not include:
                imp=permutation_importance(model,te[cols],te.fail,scoring='roc_auc',n_repeats=3,random_state=SEED,n_jobs=1,max_samples=.5)
                pd.DataFrame({'feature':cols,'importance':imp.importances_mean,'sd':imp.importances_std}).sort_values('importance',ascending=False).to_csv(OUT/'rf_importance.csv',index=False)
            pd.DataFrame(rows).to_csv(OUT/'final_metrics.csv',index=False)
        for name,s in [('Historical failure baseline',te.prior_fail_rate.fillna(dev.fail.mean()).to_numpy()),('Constant baseline',np.full(len(te),dev.fail.mean()))]:
            v=va.prior_fail_rate.fillna(tr.fail.mean()).to_numpy() if name.startswith('Historical') else np.full(len(va),tr.fail.mean()); t=threshold(va.fail,v)
            rows.append(dict(scope=scope,model=name,training_n=len(dev),test_n=len(te),base_rate=te.fail.mean(),threshold=t,validation_auc=roc_auc_score(va.fail,v),**metrics(te.fail,s,t,True)))
            curves.append((name,s))
        for kind in ['ROC','PR']:
            fig,ax=plt.subplots(figsize=(7,5))
            for name,s in curves:
                if kind=='ROC': x,y,_=roc_curve(te.fail,s); label=f'{name} ({roc_auc_score(te.fail,s):.3f})'
                else: y,x,_=precision_recall_curve(te.fail,s); label=f'{name} ({average_precision_score(te.fail,s):.3f})'
                ax.plot(x,y,label=label)
            if kind=='ROC': ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='False positive rate',ylabel='True positive rate')
            else: ax.axhline(te.fail.mean(),ls='--',color='gray'); ax.set(xlabel='Recall',ylabel='Precision')
            ax.set_title(f'2026 {kind}: {scope}'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT/f'{kind}_{scope}.png',dpi=160); plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/'final_metrics.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(OUT/'test_predictions.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    import shutil
    shutil.make_archive(str(ROOT/'final_eval_output'),'zip',OUT)
if __name__=='__main__': main()
