from models_v2 import *
from pathlib import Path
from joblib import Parallel, delayed
m=pd.read_csv(Path(__file__).with_name('food_model_v2.csv'),parse_dates=['date'],dtype={'month':str,'dow':str}); tr=m[m.split.eq('train')].reset_index(drop=True); va=m[m.split.eq('val')]
CAP=10000
splits=folds(tr)
def sample(a,seed): return np.sort(np.random.default_rng(seed).choice(a,min(CAP,len(a)),replace=False))
def model(include,c,g):
 cats=[x for x in CATS if include or x!='insp_type']; cols=cats+NUMS
 pre=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',min_frequency=20),cats),('num',make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),NUMS)])
 return make_pipeline(pre,SVC(C=c,gamma=g,cache_size=256,random_state=SEED)),cols
def run(include,c,g):
 scores=[]
 for i,(a,b) in enumerate(splits):
  mod,cols=model(include,c,g); a=sample(a,SEED+i); mod.fit(tr.iloc[a][cols],tr.fail.iloc[a]); scores.append(roc_auc_score(tr.fail.iloc[b],mod.decision_function(tr.iloc[b][cols])))
 return dict(include_type=include,C=c,gamma=g,cv_auc=np.mean(scores),cv_sd=np.std(scores))
if __name__=='__main__':
 rows=Parallel(n_jobs=4)(delayed(run)(i,c,g) for i in [True,False] for c in [.1,1,10] for g in ['scale',.01]); r=pd.DataFrame(rows); r['selected']=False
 for i in [True,False]:
  j=r[r.include_type==i].cv_auc.idxmax(); r.loc[j,'selected']=True; mod,cols=model(i,r.loc[j,'C'],r.loc[j,'gamma']); a=sample(np.arange(len(tr)),SEED); mod.fit(tr.iloc[a][cols],tr.fail.iloc[a]); p=mod.decision_function(va[cols]); r.loc[j,'validation_auc']=roc_auc_score(va.fail,p); r.loc[j,'validation_ap']=average_precision_score(va.fail,p)
 r.to_csv(Path(__file__).with_name('svm_validation_10000.csv'),index=False); print(r.to_string(index=False))
