import sys, re
import numpy as np
import pandas as pd

def prepare(raw):
    d=pd.read_csv(raw,dtype=str,usecols=['Inspection ID','License #','Inspection Date','Results','Violations','Inspection Type','Risk','Facility Type','Latitude','Longitude'])
    d['date']=pd.to_datetime(d['Inspection Date'],format='%m/%d/%Y')
    d['lic']=pd.to_numeric(d['License #'],errors='coerce')
    d=d.loc[d.date.ge('2019-01-01') & d.lic.gt(0) & d.Results.isin(['Pass','Pass w/ Conditions','Fail'])].drop_duplicates('Inspection ID').copy()
    d['fail']=d.Results.eq('Fail').astype(int)
    d['conditional']=d.Results.eq('Pass w/ Conditions').astype(int)
    pat=re.compile(r'(?:^|\|)\s*(\d{1,2})\.\s+[A-Z]')
    d['viol_count']=d.Violations.map(lambda v: len(pat.findall(v)) if isinstance(v,str) and pat.search(v) else np.nan)
    h=d.groupby(['lic','date'],as_index=False).agg(n=('fail','size'),f=('fail','sum'),c=('conditional','sum'),v=('viol_count','sum'),nv=('viol_count','count'))
    h=h.sort_values(['lic','date']); g=h.groupby('lic',sort=False)
    for col in ['n','f','c','v','nv']: h['prior_'+col]=g[col].cumsum()-h[col]
    h['prior_fail_rate']=h.prior_f/h.prior_n.replace(0,np.nan)
    h['prior_conditional_rate']=h.prior_c/h.prior_n.replace(0,np.nan)
    h['prior_mean_viol']=h.prior_v/h.prior_nv.replace(0,np.nan)
    h['prev_fail_rate']=g['f'].shift()/g['n'].shift()
    h['prev_mean_viol']=g['v'].shift()/g['nv'].shift().replace(0,np.nan)
    h['days_since_prev']=(h.date-g.date.shift()).dt.days
    h['recent_fail_rate']=g['f'].transform(lambda s:s.shift().rolling(3,min_periods=1).sum())/g['n'].transform(lambda s:s.shift().rolling(3,min_periods=1).sum())
    h['has_history']=h.prior_n.gt(0).astype(int)
    hist=['prior_n','prior_f','prior_fail_rate','prior_conditional_rate','prior_mean_viol','prev_fail_rate','prev_mean_viol','days_since_prev','recent_fail_rate','has_history']
    d=d.merge(h[['lic','date']+hist],on=['lic','date'],validate='many_to_one')
    t=d['Inspection Type'].fillna('Other')
    d['insp_type']=np.select([t.str.contains('Re-?inspection',case=False),t.str.contains('Complaint',case=False),t.eq('Canvass'),t.eq('License'),t.str.contains('Poisoning',case=False)],['reinspection','complaint','canvass','license','poisoning'],'other')
    d['risk']=d.Risk.fillna('Unknown'); d['facility']=d['Facility Type'].fillna('Unknown').str.strip().str.lower()
    d['month']=d.date.dt.month.astype(str); d['dow']=d.date.dt.dayofweek.astype(str)
    for a,b in [('lat','Latitude'),('lon','Longitude')]: d[a]=pd.to_numeric(d[b],errors='coerce')
    d=d.loc[d.date.between('2022-03-01','2026-11-25')].copy()
    d['split']=np.select([d.date.lt('2025-01-01'),d.date.lt('2026-01-01')],['train','val'],'test')
    assert d.days_since_prev.dropna().gt(0).all()
    return d[['Inspection ID','lic','date','fail','split','insp_type','risk','facility','month','dow','lat','lon']+hist].sort_values('date').reset_index(drop=True)

if __name__=='__main__':
    m=prepare(sys.argv[1]); m.to_csv(sys.argv[2],index=False)
    print(m.groupby('split').agg(n=('fail','size'),start=('date','min'),end=('date','max')))
    print(m[m.split!='test'].groupby('split').fail.mean())
