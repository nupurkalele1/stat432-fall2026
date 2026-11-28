import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, average_precision_score
SEED=308
CATS=['risk','facility','month','dow','insp_type']
NUMS=['lat','lon','prior_n','prior_f','prior_fail_rate','prior_conditional_rate','prior_mean_viol','prev_fail_rate','prev_mean_viol','days_since_prev','recent_fail_rate','has_history']
def folds(d):
    dates=np.sort(d.date.unique())
    return [(np.flatnonzero(d.date.isin(dates[a])),np.flatnonzero(d.date.isin(dates[b]))) for a,b in TimeSeriesSplit(n_splits=6).split(dates)]
def run(m, include_type=True):
    tr=m[m.split.eq('train')].reset_index(drop=True); va=m[m.split.eq('val')]
    cats=[c for c in CATS if include_type or c!='insp_type']; cols=cats+NUMS
    pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',min_frequency=20),cats),('num',make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),NUMS)])
    specs=[('Logistic',LogisticRegression(max_iter=2000,random_state=SEED),{'logisticregression__C':[.01,.1,1]}),('Random Forest',RandomForestClassifier(n_estimators=150,n_jobs=2,random_state=SEED),{'randomforestclassifier__min_samples_leaf':[10,30,100],'randomforestclassifier__max_features':['sqrt',.5]}),('SVM',SVC(cache_size=512,random_state=SEED),{'svc__C':[.1,1,10],'svc__gamma':['scale',.01]})]
    rows=[]
    for name,model,grid in specs:
        search=GridSearchCV(make_pipeline(pre,model),grid,cv=folds(tr),scoring='roc_auc',n_jobs=1)
        search.fit(tr[cols],tr.fail)
        fitted=search.best_estimator_; scores=fitted.decision_function(va[cols]) if hasattr(fitted,'decision_function') else fitted.predict_proba(va[cols])[:,1]
        rows.append(dict(model=name,cv_auc=search.best_score_,validation_auc=roc_auc_score(va.fail,scores),validation_ap=average_precision_score(va.fail,scores),params=str(search.best_params_)))
        print(rows[-1],flush=True)
    return pd.DataFrame(rows)
if __name__=='__main__':
    import sys
    m=pd.read_csv(sys.argv[1],parse_dates=['date'],dtype={'month':str,'dow':str}); run(m).to_csv('validation_v2.csv',index=False)
