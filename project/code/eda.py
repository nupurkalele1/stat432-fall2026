"""Descriptive EDA for the cleaned Chicago inspection cohort. No model fitting."""
import argparse
from pathlib import Path
import shutil
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='food_model_v2.csv'); p.add_argument('--out',default='eda_output'); a=p.parse_args()
    out=Path(a.out); out.mkdir(exist_ok=True)
    d=pd.read_csv(a.data,parse_dates=['date']); assert d['Inspection ID'].is_unique and set(d.fail)=={0,1}
    assert set(d.split)=={'train','val','test'}
    dev=d[d.split!='test'].copy(); hist=dev[dev.has_history==1].copy()
    def save(name):
        plt.tight_layout(); plt.savefig(out/(name+'.png'),dpi=200,bbox_inches='tight'); plt.close()
    def summary(frame,key,name):
        t=frame.groupby(key,dropna=False).fail.agg(n='size',failures='sum',failure_rate='mean').reset_index(); t.to_csv(out/(name+'.csv'),index=False); return t
    splits=d.groupby('split').agg(n=('fail','size'),failures=('fail','sum'),failure_rate=('fail','mean'),start=('date','min'),end=('date','max'),licenses=('lic','nunique')); splits.to_csv(out/'split_summary.csv')
    summary(d,['split','has_history'],'history_coverage')
    pd.DataFrame({'dtype':dev.dtypes.astype(str),'missing_n':dev.isna().sum(),'missing_pct':100*dev.isna().mean(),'unique_n':dev.nunique()}).to_csv(out/'column_summary.csv')
    missing=dev.isna().mean().mul(100).sort_values(); missing.plot.barh(figsize=(8,7)); plt.xlabel('Missing (%)'); plt.title('Development data: missing values'); save('missingness')
    counts=dev.fail.value_counts().reindex([0,1],fill_value=0); counts.index=['Pass / conditional pass','Fail']; counts.to_csv(out/'target_counts.csv'); counts.plot.bar(rot=0); plt.ylabel('Inspections'); plt.title('Development outcomes'); save('target_distribution')
    dev['calendar_month']=dev.date.dt.to_period('M').astype(str); monthly=summary(dev,'calendar_month','monthly_rates'); plt.figure(figsize=(11,4)); plt.plot(pd.to_datetime(monthly.calendar_month),monthly.failure_rate*100,marker='.',linewidth=1.5); plt.ylabel('Failure rate (%)'); plt.title('Monthly failure rates, development period'); save('monthly_rates')
    for col in ['facility','risk','insp_type','has_history']:
        t=summary(dev,col,col+'_summary'); top=t.nlargest(12,'n').sort_values('failure_rate'); plt.figure(figsize=(8,5)); plt.barh(top[col].astype(str),100*top.failure_rate); plt.xlabel('Failure rate (%)'); plt.title(f'{col}: most frequent categories'); save(col+'_rates')
    features=['prior_n','prior_f','prior_fail_rate','prior_conditional_rate','prior_mean_viol','prev_fail_rate','prev_mean_viol','days_since_prev','recent_fail_rate']
    hist[features].describe().T.to_csv(out/'historical_feature_summary.csv'); hist.groupby('fail')[features].mean().to_csv(out/'historical_means_by_outcome.csv')
    for col in features:
        x=hist[col].dropna(); plt.figure(figsize=(6,4)); plt.hist(x,bins=35); plt.xlabel(col); plt.ylabel('Inspections'); plt.title('Development inspections with history'); save('distribution_'+col)
    corr=hist[features+['fail']].corr(method='spearman'); corr.to_csv(out/'spearman_correlation.csv'); fig,ax=plt.subplots(figsize=(9,8)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(corr)),corr.columns,rotation=60,ha='right'); ax.set_yticks(range(len(corr)),corr.columns); fig.colorbar(im,ax=ax,label='Spearman correlation'); save('correlation')
    hist['gap']=pd.cut(hist.days_since_prev,[0,30,90,180,365,np.inf],right=False,labels=['<30','30–89','90–179','180–364','365+']); t=summary(hist,'gap','recency_rates'); plt.bar(t.gap.astype(str),100*t.failure_rate); plt.ylabel('Failure rate (%)'); plt.xlabel('Days since previous inspection'); save('recency_rates')
    (out/'method.txt').write_text('EDA uses development data (train + validation) except split summary and history coverage. Unit is inspection, not unique establishment. Rates are descriptive and unadjusted; repeated licenses and scheduling confounding limit interpretation. Missing historical values are not zero. Inspection type is descriptive only, excluded from primary prediction. Cleaned data combines pass and conditional pass. Raw filtering counts require original export and preprocessing audit. No model selection or changes based on these outputs. Previous exposure to test data limits holdout claims.\n')
    shutil.make_archive(str(out),'zip',out); print(splits.to_string()); print('Created',str(out)+'.zip')
if __name__=='__main__': main()
