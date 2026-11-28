import json, math
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix, brier_score_loss, precision_recall_curve)

CFG = json.load(open('out/config.json'))
HP = {k: v for k, v in CFG['frozen_hyperparameters'].items()}
SEED = HP['random_state']
NUM = CFG['predictors']['numeric_passthrough_native_NaN']
ALL_FEATS = NUM + ['risk', 'facility']

def load():
    df = pd.read_csv('data.csv', parse_dates=['date'])
    df = df.sort_values(['date', 'Inspection ID']).reset_index(drop=True)
    return df

def split_masks(df):
    p = CFG['periods']
    d = df['date']
    tr = (d >= p['train'][0]) & (d <= p['train'][1])
    va = (d >= p['validation'][0]) & (d <= p['validation'][1])
    te = (d >= p['test'][0]) & (d <= p['test'][1])
    return tr, va, te

def make_pipe(feats):
    num = [f for f in feats if f in NUM]
    tfs = []
    if num: tfs.append(('num', 'passthrough', num))
    if 'risk' in feats:
        tfs.append(('risk', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan), ['risk']))
    if 'facility' in feats:
        tfs.append(('fac', OneHotEncoder(min_frequency=200, handle_unknown='infrequent_if_exist', sparse_output=False), ['facility']))
    ct = ColumnTransformer(tfs, remainder='drop', verbose_feature_names_out=False)
    rf = RandomForestClassifier(n_estimators=HP['n_estimators'], min_samples_leaf=HP['min_samples_leaf'],
                                max_features=HP['max_features'], random_state=SEED, n_jobs=-1,
                                class_weight=HP['class_weight'], bootstrap=HP['bootstrap'], criterion=HP['criterion'],
                                max_depth=HP['max_depth'])
    return Pipeline([('prep', ct), ('rf', rf)])

def order_desc(score, ids):
    """deterministic ranking: score desc, then Inspection ID asc"""
    return np.lexsort((np.asarray(ids), -np.asarray(score)))

def prec_at_frac(y, score, ids, frac):
    n = len(y); K = int(math.ceil(frac * n))
    o = order_desc(score, ids)[:K]
    return float(np.mean(np.asarray(y)[o])), K

def pick_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    p, r = p[:-1], r[:-1]
    f1 = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    best = np.flatnonzero(f1 == f1.max())[-1]   # ties -> larger threshold (thresholds ascending)
    return float(t[best]), float(f1[best])

def full_metrics(y, s, ids, thr, fracs=(0.10, 0.05, 0.20)):
    y = np.asarray(y); s = np.asarray(s)
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = dict(n=int(len(y)), n_pos=int(y.sum()), prevalence=float(y.mean()), threshold=float(thr),
             roc_auc=float(roc_auc_score(y, s)), average_precision=float(average_precision_score(y, s)),
             accuracy=float(accuracy_score(y, pred)), precision=float(precision_score(y, pred, zero_division=0)),
             recall=float(recall_score(y, pred, zero_division=0)), f1=float(f1_score(y, pred, zero_division=0)),
             brier=float(brier_score_loss(y, s)), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
             n_flagged_by_threshold=int(pred.sum()))
    for f in fracs:
        pk, K = prec_at_frac(y, s, ids, f)
        m[f'precision_at_top{int(f*100)}pct'] = pk
        m[f'K_top{int(f*100)}pct'] = K
        m[f'lift_top{int(f*100)}pct'] = pk / m['prevalence']
    return m
