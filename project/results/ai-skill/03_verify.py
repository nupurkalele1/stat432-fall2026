"""Independent recomputation of reported metrics from the saved prediction files (numpy/scipy/csv only; no sklearn)."""
import csv, json, math, sys
import numpy as np
from scipy.stats import rankdata

M = json.load(open('out/metrics.json')); R = json.load(open('out/robustness.json'))
def read(path, scorecol):
    rows = list(csv.DictReader(open(path)))
    return (np.array([int(r['Inspection ID']) for r in rows]), np.array([int(r['y_true']) for r in rows]),
            np.array([float(r[scorecol]) for r in rows]), np.array([int(r['pred']) for r in rows]), rows)

def auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def ap(y, s):
    # step-wise AP over distinct score thresholds (same definition as sklearn)
    o = np.argsort(-s, kind='stable'); ys, ss = y[o], s[o]
    last = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]
    tp = np.cumsum(ys)[last]; n = last + 1
    prec = tp / n; rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))
def metrics(ids, y, s, pred, thr):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp); rec = tp / (tp + fn)
    out = dict(roc_auc=auc(y, s), average_precision=ap(y, s), accuracy=(tp + tn) / len(y), precision=prec, recall=rec,
               f1=2 * prec * rec / (prec + rec), brier=float(np.mean((s - y) ** 2)), tp=tp, fp=fp, fn=fn, tn=tn)
    K = math.ceil(0.10 * len(y)); order = sorted(range(len(y)), key=lambda i: (-s[i], ids[i]))[:K]
    out['precision_at_top10pct'] = float(np.mean([y[i] for i in order])); out['K_top10pct'] = K
    return out, set(order)

fails = []
def cmp(tag, mine, ref):
    for k, v in mine.items():
        ok = abs(v - ref[k]) < 1e-9
        print(f'{"OK  " if ok else "FAIL"} {tag:12s} {k:22s} recomputed={v:.10f} reported={ref[k]:.10f}')
        if not ok: fails.append((tag, k))

ids, y, s, pred, rows = read('out/predictions_test.csv', 'score')
thr = M['info']['threshold']['value']
assert ((s >= thr).astype(int) == pred).all(), 'pred column inconsistent with threshold'
mine, topset = metrics(ids, y, s, pred, thr); cmp('test', mine, M['test_final_model'])
flag = np.array([int(r['flag_top10pct']) for r in rows]); assert set(np.flatnonzero(flag)) == topset, 'flag_top10pct mismatch'
print('OK   flag_top10pct equals independently ranked top-K set;  pred column equals (score>=threshold)')
idv, yv, sv, pv, _ = read('out/predictions_validation_trainonly.csv', 'score_trainonly')
assert ((sv >= thr).astype(int) == pv).all()
minev, _ = metrics(idv, yv, sv, pv, thr); cmp('validation', minev, M['validation_trainonly_model'])

# independent threshold check: scan all distinct validation scores for max F1 (ties -> larger threshold)
best = (-1, None)
for t in np.unique(sv):
    p = sv >= t; tp = (p & (yv == 1)).sum(); f = 2 * tp / (p.sum() + yv.sum())
    if f >= best[0] - 1e-15 and (f > best[0] + 1e-15 or t > best[1]): best = (f, t)
print(f'threshold recomputed={best[1]:.12f} reported={thr:.12f} F1={best[0]:.6f}', 'OK' if abs(best[1] - thr) < 1e-12 else 'FAIL')
if abs(best[1] - thr) >= 1e-12: fails.append(('threshold', ''))

# raw-CSV checks for split sizes, using csv module only
import datetime as dt
cnt = {'train': [0, 0], 'val': [0, 0], 'test': [0, 0]}
for r in csv.DictReader(open('data.csv')):
    d = r['date']; sp = 'train' if d <= '2024-12-31' else ('val' if d <= '2025-12-31' else 'test'); cnt[sp][0] += 1; cnt[sp][1] += int(r['fail'])
print('split counts from raw csv:', cnt)
for k, name in [('train', 'train'), ('val', 'validation'), ('test', 'test')]:
    ok = cnt[k][0] == M['info']['splits'][name]['n'] and cnt[k][1] == M['info']['splits'][name]['n_pos']
    print('OK  ' if ok else 'FAIL', 'split', name, cnt[k]);
    if not ok: fails.append(('split', name))
# test IDs: no overlap with validation IDs
assert not (set(ids) & set(idv)); print('OK   no Inspection ID overlap between validation and test prediction files')
# reproducibility: re-fit is deterministic? (done in run_log: seed fixed; sensitivity full_model equals primary)
print('sensitivity full_model reproduces primary AUC:', R['sensitivity_full_matches_primary_auc'])
print('ALL CHECKS PASSED' if not fails and R['sensitivity_full_matches_primary_auc'] else f'FAILURES: {fails}')
json.dump(dict(passed=(not fails), failures=fails), open('out/verification.json', 'w'))
