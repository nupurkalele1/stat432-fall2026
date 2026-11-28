import os
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from pathlib import Path
import shutil

SEED=308
out=Path('unsupervised_output'); out.mkdir(exist_ok=True)
f=['prior_n','prior_fail_rate','prior_conditional_rate','prior_mean_viol','days_since_prev','recent_fail_rate']
d=pd.read_csv('food_model_v2.csv')
d['date']=pd.to_datetime(d.date)
assert set(d.split.unique())=={'train','val','test'} or set(d.split.unique())=={'train','validation','test'}
assert d.loc[d.split!='test','date'].max()<d.loc[d.split=='test','date'].min()
d.groupby(['split','has_history']).size().rename('n').to_csv(out/'coverage.csv')
d=d.loc[d.has_history.eq(1)].copy().reset_index(drop=True)
train=d.split.ne('test').to_numpy(); test=~train
x=d[f].copy()
for c in ['prior_n','days_since_prev']: x[c]=np.log1p(x[c])
imp=SimpleImputer(strategy='median'); sc=StandardScaler()
z=sc.fit_transform(imp.fit_transform(x.loc[train])); zall=sc.transform(imp.transform(x))
pca=PCA().fit(z); scores=pca.transform(zall)
variance=pd.DataFrame({'PC':np.arange(1,len(f)+1),'variance_ratio':pca.explained_variance_ratio_,'cumulative':pca.explained_variance_ratio_.cumsum()}); variance.to_csv(out/'pca_variance.csv',index=False)
pd.DataFrame(pca.components_.T,index=f,columns=[f'PC{i}' for i in range(1,len(f)+1)]).to_csv(out/'pca_loadings.csv')
plt.figure(); plt.plot(variance.PC,variance.cumulative,marker='o'); plt.axhline(.8,ls='--'); plt.xlabel('Number of components'); plt.ylabel('Cumulative explained variance'); plt.tight_layout(); plt.savefig(out/'pca_scree.png',dpi=180); plt.close()
# Cluster all standardized features, not just the two plotted PCs.
rng=np.random.default_rng(SEED); idx=rng.choice(len(z),min(4000,len(z)),replace=False)
rows=[]; models={}
for k in range(2,9):
    m=KMeans(n_clusters=k,n_init=20,random_state=SEED).fit(z); models[k]=m
    s=silhouette_score(z[idx],m.labels_[idx]); rows.append((k,m.inertia_,s)); print(k,s,flush=True)
tuning=pd.DataFrame(rows,columns=['k','inertia','silhouette']); tuning.to_csv(out/'k_selection.csv',index=False)
k=int(tuning.loc[tuning.silhouette.idxmax(),'k']); m=models[k]; d['cluster']=m.predict(zall)+1
fig,ax=plt.subplots(1,2,figsize=(10,4)); ax[0].plot(tuning.k,tuning.inertia,'o-'); ax[0].set(xlabel='K',ylabel='WCSS'); ax[1].plot(tuning.k,tuning.silhouette,'o-'); ax[1].set(xlabel='K',ylabel='Silhouette'); fig.tight_layout(); fig.savefig(out/'k_selection.png',dpi=180); plt.close(fig)
d['period']=np.where(test,'2026 test','development')
g=d.groupby(['period','cluster']); profiles=g[f].mean().join(g.fail.agg(n='size',failures='sum',failure_rate='mean')); profiles.to_csv(out/'cluster_profiles.csv')
d[['Inspection ID','lic','date','split','cluster','fail']].to_csv(out/'cluster_assignments.csv',index=False)
for period,mask in [('development',train),('test',test)]:
    ids=np.flatnonzero(mask); ids=rng.choice(ids,min(5000,len(ids)),replace=False)
    plt.figure(figsize=(7,5))
    for j in range(1,k+1):
        ix=ids[d.cluster.to_numpy()[ids]==j]; plt.scatter(scores[ix,0],scores[ix,1],s=8,alpha=.4,label=f'Cluster {j}')
    plt.xlabel('PC1'); plt.ylabel('PC2'); plt.legend(); plt.tight_layout(); plt.savefig(out/f'clusters_{period}.png',dpi=180); plt.close()
profiles.failure_rate.unstack(0).plot.bar(rot=0); plt.ylabel('Observed failure rate'); plt.tight_layout(); plt.savefig(out/'cluster_failure_rates.png',dpi=180); plt.close()
(out/'method.txt').write_text(f'Seed {SEED}; selected K={k} by highest development silhouette on fixed sample of {len(idx)}. Median imputation and scaling fit on development only; log1p counts and days. PCA descriptive; K-means uses all six standardized features. Outcomes used only after clustering. Unit: inspection with history, not unique establishment. Repeated licenses and prior test exposure limit inference.\n')
shutil.make_archive('unsupervised_output','zip',out)
print(variance.to_string(index=False)); print(profiles.to_string()); print('Selected K:',k)
