import json, sys, platform, hashlib, time
import numpy as np, pandas as pd, sklearn, scipy, joblib
from common import *

t0 = time.time()
df = load()
tr, va, te = split_masks(df)
assert (tr | va | te).all() and not (tr & va).any() and not (va & te).any()
# stored split column agrees with config boundaries
assert (df.loc[tr, 'split'] == 'train').all() and (df.loc[va, 'split'] == 'val').all() and (df.loc[te, 'split'] == 'test').all()
# identical timestamps stay together (splits are defined by date only)
for a, b in [(tr, va), (va, te)]:
    assert set(df.loc[a, 'date']).isdisjoint(set(df.loc[b, 'date']))

info = dict(software=dict(python=sys.version.split()[0], sklearn=sklearn.__version__, pandas=pd.__version__,
                          numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform()),
            seed=SEED, hyperparameters=HP,
            data_sha256=hashlib.sha256(open('data.csv', 'rb').read()).hexdigest(),
            config_sha256=hashlib.sha256(open('out/config.json', 'rb').read()).hexdigest(),
            splits={k: dict(start=str(df.loc[m, 'date'].min().date()), end=str(df.loc[m, 'date'].max().date()),
                            n=int(m.sum()), n_pos=int(df.loc[m, 'fail'].sum()), prevalence=float(df.loc[m, 'fail'].mean()),
                            n_entities=int(df.loc[m, 'lic'].nunique()))
                    for k, m in [('train', tr), ('validation', va), ('test', te)]})
info['splits']['train_plus_validation'] = dict(n=int((tr | va).sum()), n_pos=int(df.loc[tr | va, 'fail'].sum()),
                                               prevalence=float(df.loc[tr | va, 'fail'].mean()))
X = df[ALL_FEATS]; y = df['fail'].values; ids = df['Inspection ID'].values

# ---- Stage A: train-only fit, validation scoring, threshold selection
pipeA = make_pipe(ALL_FEATS).fit(X[tr], y[tr])
s_va = pipeA.predict_proba(X[va])[:, 1]
thr, f1_va = pick_threshold(y[va], s_va)
info['threshold'] = dict(value=thr, validation_f1_at_threshold=f1_va)
val_metrics = full_metrics(y[va], s_va, ids[va], thr)

# ---- Stage B: refit on train+validation (encoders refit too), frozen threshold on test
trva = tr | va
pipeB = make_pipe(ALL_FEATS).fit(X[trva], y[trva])
s_te = pipeB.predict_proba(X[te])[:, 1]
test_metrics = full_metrics(y[te], s_te, ids[te], thr)
# diagnostic only (no decision depends on it): train-only model scored on test, to quantify score shift from refitting
s_te_A = pipeA.predict_proba(X[te])[:, 1]
shift = dict(mean_score_refit=float(s_te.mean()), mean_score_trainonly=float(s_te_A.mean()),
             flagged_frac_refit=float((s_te >= thr).mean()), flagged_frac_trainonly=float((s_te_A >= thr).mean()),
             score_corr=float(np.corrcoef(s_te, s_te_A)[0, 1]),
             mean_val_score_trainonly=float(s_va.mean()),
             trainonly_test_roc_auc_diagnostic=float(roc_auc_score(y[te], s_te_A)),
             trainonly_test_ap_diagnostic=float(average_precision_score(y[te], s_te_A)))

# ---- Baselines (no tuning)
def baselines(ytr, dtr, dev_df, y_dev, ids_dev):
    prev = ytr.mean(); out = {}
    out['constant'] = np.full(len(dev_df), prev)
    out['entity_prior_fail_rate'] = dev_df['prior_fail_rate'].fillna(prev).values
    rr = pd.Series(ytr).groupby(dtr['risk'].values).mean()
    out['risk_category_rate'] = dev_df['risk'].map(rr).fillna(prev).values
    res = {}
    for k, s in out.items():
        r = dict(roc_auc=float(roc_auc_score(y_dev, s)), average_precision=float(average_precision_score(y_dev, s)),
                 brier=float(brier_score_loss(y_dev, s)))
        r['precision_at_top10pct'] = float(y_dev.mean()) if k == 'constant' else prec_at_frac(y_dev, s, ids_dev, 0.10)[0]
        res[k] = r
    return res
base_val = baselines(y[tr], df[tr], df[va], y[va], ids[va])
base_test = baselines(y[trva], df[trva], df[te], y[te], ids[te])

# ---- Save predictions (identifiers, labels, scores, predictions)
pv = df.loc[va, ['Inspection ID', 'lic', 'date']].copy(); pv['y_true'] = y[va]; pv['score_trainonly'] = s_va
pv['pred'] = (s_va >= thr).astype(int)
pv.to_csv('out/predictions_validation_trainonly.csv', index=False)
pt = df.loc[te, ['Inspection ID', 'lic', 'date']].copy(); pt['y_true'] = y[te]; pt['score'] = s_te
pt['pred'] = (s_te >= thr).astype(int)
K = test_metrics['K_top10pct']; o = order_desc(s_te, ids[te]); fl = np.zeros(len(pt), int); fl[o[:K]] = 1
pt['flag_top10pct'] = fl; pt['score_trainonly_DIAGNOSTIC'] = s_te_A
pt.to_csv('out/predictions_test.csv', index=False)
joblib.dump(dict(pipeB=pipeB, thr=thr), 'out/final_model.joblib', compress=3)

res = dict(info=info, validation_trainonly_model=val_metrics, test_final_model=test_metrics, refit_score_shift=shift,
           baselines_validation=base_val, baselines_test=base_test, runtime_sec=time.time() - t0)
json.dump(res, open('out/metrics.json', 'w'), indent=2)
print(json.dumps(res, indent=2))
print('encoded feature names:', list(pipeB.named_steps['prep'].get_feature_names_out()))
