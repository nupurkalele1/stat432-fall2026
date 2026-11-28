import json, time
import numpy as np, pandas as pd, joblib
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.inspection import permutation_importance
from common import *

t0 = time.time()
df = load(); tr, va, te = split_masks(df); trva = tr | va
M = json.load(open('out/metrics.json')); thr = M['info']['threshold']['value']
pt = pd.read_csv('out/predictions_test.csv', parse_dates=['date'])
dte = df[te].reset_index(drop=True)
assert (dte['Inspection ID'].values == pt['Inspection ID'].values).all()
y = pt.y_true.values; s = pt.score.values; ids = pt['Inspection ID'].values; lic = pt.lic.values
out = {}

# ---------- 1. Entity-level bootstrap on test (frozen model, frozen threshold)
rng = np.random.default_rng(SEED)
ents, inv = np.unique(lic, return_inverse=True)
rows_by_ent = [np.flatnonzero(inv == i) for i in range(len(ents))]
B = CFG['bootstrap']['repetitions']
keys = ['roc_auc', 'average_precision', 'accuracy', 'precision', 'recall', 'f1', 'brier', 'precision_at_top10pct']
bs = {k: [] for k in keys}
for b in range(B):
    pick = rng.integers(0, len(ents), len(ents))
    idx = np.concatenate([rows_by_ent[i] for i in pick])
    yy, ss, ii = y[idx], s[idx], ids[idx]
    pred = (ss >= thr).astype(int); tp = (pred & yy).sum(); fp = (pred & (1 - yy)).sum(); fn = ((1 - pred) & yy).sum()
    bs['roc_auc'].append(roc_auc_score(yy, ss)); bs['average_precision'].append(average_precision_score(yy, ss))
    bs['accuracy'].append((pred == yy).mean()); bs['precision'].append(tp / max(tp + fp, 1)); bs['recall'].append(tp / max(tp + fn, 1))
    bs['f1'].append(2 * tp / max(2 * tp + fp + fn, 1)); bs['brier'].append(brier_score_loss(yy, ss))
    # tie rule within resample: score desc, then Inspection ID asc (duplicated rows are identical so order is irrelevant)
    bs['precision_at_top10pct'].append(prec_at_frac(yy, ss, ii, 0.10)[0])
out['bootstrap'] = {k: dict(point=M['test_final_model'][k], mean=float(np.mean(v)), lo95=float(np.percentile(v, 2.5)),
                            hi95=float(np.percentile(v, 97.5)), sd=float(np.std(v, ddof=1))) for k, v in bs.items()}
out['bootstrap_meta'] = dict(repetitions=B, seed=SEED, n_entities=int(len(ents)), unit='lic clusters, with replacement')
# bootstrap: lift of top-10% precision over prevalence and AUC>0.5 probability
out['bootstrap_extra'] = dict(frac_reps_auc_gt_0_5=float(np.mean(np.array(bs['roc_auc']) > 0.5)))
print('bootstrap done', time.time() - t0)

# ---------- 2. Subgroups
def grp(mask, name):
    yy, ss, ii = y[mask], s[mask], ids[mask]
    r = dict(group=name, n=int(mask.sum()), n_pos=int(yy.sum()), prevalence=float(yy.mean()))
    if 0 < yy.sum() < len(yy):
        r['roc_auc'] = float(roc_auc_score(yy, ss)); r['average_precision'] = float(average_precision_score(yy, ss))
    pred = (ss >= thr)
    r['precision_at_threshold'] = float(yy[pred].mean()) if pred.sum() else None
    r['recall_at_threshold'] = float(pred[yy == 1].mean()) if yy.sum() else None
    r['mean_score'] = float(ss.mean())
    return r
rows = []
q = pt.date.dt.quarter.values
for k in [1, 2, 3, 4]:
    rows.append(dict(grp(q == k, f'2026 Q{k}' + (' (to 2026-11-25)' if k == 4 else '')), dimension='time'))
seen_ids = set(df.loc[trva, 'lic'])
seen = np.array([l in seen_ids for l in lic])
rows.append(dict(grp(seen, 'seen entity (>=1 inspection in train/validation period)'), dimension='entity'))
rows.append(dict(grp(~seen, 'unseen entity (no inspection in train/validation period)'), dimension='entity'))
hh = dte['has_history'].values == 1
rows.append(dict(grp(hh, 'has_history=1'), dimension='history'))
rows.append(dict(grp(~hh, 'has_history=0 (first known inspection)'), dimension='history'))
gap = dte['days_since_prev'].values
rows.append(dict(grp(np.nan_to_num(gap, nan=-1) >= 30, 'days_since_prev >= 30'), dimension='prev_gap'))
rows.append(dict(grp((np.nan_to_num(gap, nan=-1) >= 0) & (np.nan_to_num(gap, nan=-1) < 30), 'days_since_prev < 30'), dimension='prev_gap'))
pd.DataFrame(rows).to_csv('out/subgroup_performance.csv', index=False)
out['subgroups'] = rows
# cross-tab sanity: seen vs has_history
out['seen_vs_has_history_crosstab'] = pd.crosstab(seen, hh).to_dict()

# ---------- 3. Calibration (10 equal-count groups)
o = order_desc(s, ids)  # high to low
grp_id = np.empty(len(s), int); grp_id[o] = np.arange(len(s)) * 10 // len(s)  # 0 = highest scores
cal = pd.DataFrame(dict(g=grp_id, y=y, s=s)).groupby('g').agg(n=('y', 'size'), mean_predicted=('s', 'mean'), observed_rate=('y', 'mean')).reset_index()
cal['group_from_highest_score'] = cal['g'] + 1; cal = cal.drop(columns='g')
cal.to_csv('out/calibration_deciles.csv', index=False)
out['calibration_max_abs_gap'] = float((cal.mean_predicted - cal.observed_rate).abs().max())
out['calibration_mean_signed_gap'] = float(s.mean() - y.mean())
# calibration slope/intercept via logistic regression of y on logit(score) (descriptive)
from sklearn.linear_model import LogisticRegression
lg = np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))
lr = LogisticRegression(C=1e6, max_iter=1000).fit(lg.reshape(-1, 1), y)
out['calibration_slope'] = float(lr.coef_[0, 0]); out['calibration_intercept'] = float(lr.intercept_[0])
print('calibration done', time.time() - t0)

# ---------- 4. Sensitivity variants (fixed hyper-parameters, refit on train+val, no selection, threshold-free metrics)
Xall = df[ALL_FEATS]; yall = df['fail'].values
sens = {}
variants = {'full_model': []}
for k, v in CFG['sensitivity_variants_descriptive_only'].items():
    variants[k] = v
for name, drop in variants.items():
    feats = [f for f in ALL_FEATS if f not in drop]
    p = make_pipe(feats).fit(Xall[trva], yall[trva])
    sc = p.predict_proba(Xall[te])[:, 1]
    sens[name] = dict(dropped=drop, n_features_raw=len(feats), roc_auc=float(roc_auc_score(y, sc)),
                      average_precision=float(average_precision_score(y, sc)), brier=float(brier_score_loss(y, sc)),
                      precision_at_top10pct=prec_at_frac(y, sc, ids, 0.10)[0])
    print(name, sens[name]['roc_auc'], time.time() - t0)
# reproducibility check: full_model variant must equal primary scores
out['sensitivity'] = sens
out['sensitivity_full_matches_primary_auc'] = bool(abs(sens['full_model']['roc_auc'] - M['test_final_model']['roc_auc']) < 1e-12)

# ---------- 5. Permutation importance on test with the refit model (raw-feature level; facility one-hot permuted jointly)
bundle = joblib.load('out/final_model.joblib'); pipeB = bundle['pipeB']
Xte = dte[ALL_FEATS]
pi = permutation_importance(pipeB, Xte, y, scoring='roc_auc', n_repeats=CFG['permutation_importance']['repeats'],
                            random_state=SEED, n_jobs=1)
imp = pd.DataFrame(dict(feature=ALL_FEATS, auc_drop_mean=pi.importances_mean, auc_drop_sd=pi.importances_std)).sort_values('auc_drop_mean', ascending=False)
# grouped permutation (joint row-shuffle) to address correlated predictors
groups = {'cumulative_history (prior_n, prior_f, prior_fail_rate, prior_conditional_rate, prior_mean_viol)': ['prior_n', 'prior_f', 'prior_fail_rate', 'prior_conditional_rate', 'prior_mean_viol'],
          'recent_inspection (prev_fail_rate, prev_mean_viol, days_since_prev, recent_fail_rate)': ['prev_fail_rate', 'prev_mean_viol', 'days_since_prev', 'recent_fail_rate'],
          'all_history (cumulative + recent + has_history)': ['prior_n', 'prior_f', 'prior_fail_rate', 'prior_conditional_rate', 'prior_mean_viol', 'prev_fail_rate', 'prev_mean_viol', 'days_since_prev', 'recent_fail_rate', 'has_history'],
          'location (lat, lon)': ['lat', 'lon'], 'calendar (month, dow)': ['month', 'dow'], 'facility_and_risk': ['facility', 'risk']}
base_auc = roc_auc_score(y, pipeB.predict_proba(Xte)[:, 1]); grng = np.random.default_rng(SEED); grows = []
for gname, cols in groups.items():
    drops = []
    for r in range(CFG['permutation_importance']['repeats']):
        perm = grng.permutation(len(Xte)); Xp = Xte.copy(); Xp[cols] = Xte[cols].values[perm]
        drops.append(base_auc - roc_auc_score(y, pipeB.predict_proba(Xp)[:, 1]))
    grows.append(dict(group=gname, auc_drop_mean=float(np.mean(drops)), auc_drop_sd=float(np.std(drops, ddof=1))))
imp.to_csv('out/permutation_importance_features.csv', index=False)
pd.DataFrame(grows).to_csv('out/permutation_importance_groups.csv', index=False)
out['permutation_base_auc'] = float(base_auc)
print(imp.to_string()); print(pd.DataFrame(grows).to_string())

# impurity importance (descriptive, biased toward high-cardinality) for completeness
fi = pd.DataFrame(dict(feature=pipeB.named_steps['prep'].get_feature_names_out(), impurity_importance=pipeB.named_steps['rf'].feature_importances_)).sort_values('impurity_importance', ascending=False)
fi.to_csv('out/impurity_importance_encoded.csv', index=False)
out['runtime_sec'] = time.time() - t0
json.dump(out, open('out/robustness.json', 'w'), indent=2)
print(json.dumps({k: out[k] for k in ['bootstrap', 'calibration_slope', 'calibration_intercept', 'calibration_max_abs_gap', 'sensitivity_full_matches_primary_auc']}, indent=1))
print(pd.DataFrame(rows).to_string()); print(cal.to_string())
