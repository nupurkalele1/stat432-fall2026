import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
M = json.load(open('out/metrics.json')); R = json.load(open('out/robustness.json'))
pt = pd.read_csv('out/predictions_test.csv'); y = pt.y_true.values; s = pt.score.values
BLUE, ORANGE, TXT, SUB, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': SUB, 'xtick.color': SUB, 'ytick.color': SUB,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .6,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white', 'text.color': TXT})
def finish(ax, title, sub=None):
    ax.set_title(title, loc='left', fontsize=12, color=TXT, pad=18 if sub else 8, fontweight='bold')
    if sub: ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=SUB)

# ROC
fpr, tpr, _ = roc_curve(y, s); fig, ax = plt.subplots(figsize=(5.6, 5))
ax.plot(fpr, tpr, color=BLUE, lw=2, label=f"Random Forest (AUC {M['test_final_model']['roc_auc']:.3f})")
ax.plot([0, 1], [0, 1], color=ORANGE, lw=1.5, ls='--', label='Constant / chance (AUC 0.500)')
b = R['bootstrap']['roc_auc']; ax.text(.45, .12, f"95% entity-bootstrap CI: {b['lo95']:.3f}–{b['hi95']:.3f}", color=SUB, fontsize=9)
ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate'); ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1, .2))
finish(ax, 'ROC curve, 2026 test period', f"n = {len(y):,} inspections; prevalence {y.mean():.1%}"); fig.tight_layout(); fig.savefig('out/roc_curve_test.png', dpi=160); plt.close()
# PR
p, r, _ = precision_recall_curve(y, s); p, r = p[:-1], r[:-1]; keep = r > 0; p, r = p[keep], r[keep]; fig, ax = plt.subplots(figsize=(5.6, 5))
ax.plot(r, p, color=BLUE, lw=2, label=f"Random Forest (AP {M['test_final_model']['average_precision']:.3f})")
ax.axhline(y.mean(), color=ORANGE, lw=1.5, ls='--', label=f'Prevalence / constant (AP {y.mean():.3f})')
ax.scatter([M['test_final_model']['recall']], [M['test_final_model']['precision']], color=BLUE, zorder=5, s=40, edgecolor='white', linewidth=1.5)
ax.annotate('frozen threshold', (M['test_final_model']['recall'], M['test_final_model']['precision']), xytext=(8, 14), textcoords='offset points', fontsize=9, color=SUB)
ax.set_xlabel('Recall'); ax.set_ylabel('Precision'); ax.set_ylim(0, 1); ax.legend(frameon=False, loc='upper right')
finish(ax, 'Precision–recall curve, 2026 test period', 'Threshold frozen from 2025 validation (F1-optimal)'); fig.tight_layout(); fig.savefig('out/pr_curve_test.png', dpi=160); plt.close()
# Calibration
cal = pd.read_csv('out/calibration_deciles.csv'); fig, ax = plt.subplots(figsize=(5.6, 5))
ax.plot([0, .5], [0, .5], color=GRID, lw=1.5, label='Perfect calibration'); ax.plot(cal.mean_predicted, cal.observed_rate, color=BLUE, lw=2, marker='o', ms=7, markeredgecolor='white', label='Score deciles (equal count)')
ax.set_xlabel('Mean predicted probability'); ax.set_ylabel('Observed failure rate'); ax.legend(frameon=False, loc='upper left')
finish(ax, 'Calibration, 2026 test period', f"Brier {M['test_final_model']['brier']:.4f}; slope {R['calibration_slope']:.2f}, intercept {R['calibration_intercept']:.2f}"); fig.tight_layout(); fig.savefig('out/calibration_test.png', dpi=160); plt.close()
# Permutation importance
imp = pd.read_csv('out/permutation_importance_features.csv').sort_values('auc_drop_mean'); fig, ax = plt.subplots(figsize=(6.4, 5.6))
ax.barh(imp.feature, imp.auc_drop_mean, xerr=imp.auc_drop_sd, color=BLUE, height=.6, error_kw=dict(ecolor=SUB, lw=1)); ax.axvline(0, color=SUB, lw=.8)
ax.set_xlabel('Drop in test ROC-AUC when feature is permuted (mean ± SD, 20 repeats)'); ax.grid(axis='y', visible=False)
finish(ax, 'Permutation importance (test, final model)', 'Predictive reliance, not causal effect; correlated history features share credit'); fig.tight_layout(); fig.savefig('out/permutation_importance.png', dpi=160); plt.close()
# By quarter
sg = pd.read_csv('out/subgroup_performance.csv'); q = sg[sg.dimension == 'time']; fig, ax = plt.subplots(figsize=(6.2, 4.4))
lab = [g.replace(' (to 2026-11-25)', '*') for g in q.group]
ax.plot(lab, q.roc_auc, color=BLUE, marker='o', lw=2, ms=7, markeredgecolor='white', label='ROC-AUC'); ax.plot(lab, q.average_precision, color=ORANGE, marker='o', lw=2, ms=7, markeredgecolor='white', label='Average precision')
ax.plot(lab, q.prevalence, color=SUB, lw=1.2, ls='--', label='Prevalence'); ax.set_ylim(0, .8); ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(.5, .98))
ax.set_ylabel('Metric value')
finish(ax, 'Performance by 2026 quarter', '*Q4 is partial (through 2026-11-25), n = 1,585'); fig.tight_layout(); fig.savefig('out/performance_by_quarter.png', dpi=160); plt.close()
print('plots done')
