# Temporal Random Forest — Chicago food inspection failures (locked evaluation mode)

All numbers below were computed by `code/01_model.py`, `02_robustness.py`, and `04_plots.py`, then independently recomputed from the saved prediction files by `03_verify.py` (all checks passed; see §8). Retrospective evaluation only — this is not prospective evidence. **The 2026 test period is not an untouched holdout (see §7).** Revised after user clarifications (§9); no model, predictor, threshold or evaluation result was changed.

## 1. Setup
| Item | Value |
|---|---|
| Target | `fail` (1 = failed inspection) |
| Train | 2022-03-01 → 2024-12-31, n = 43,694, prevalence 23.78% |
| Validation | 2025-01-02 → 2025-12-31, n = 16,021, prevalence 21.08% |
| Test | 2026-01-02 → 2026-11-25 (data end), n = 12,425, prevalence 21.25% |
| Train+validation (final refit) | n = 59,715, prevalence 23.05% |
| Frozen hyperparameters | 300 trees, min_samples_leaf 30, max_features sqrt, seed 308 (all other sklearn defaults; no class weights) |
| Tuning | **None in this run** (locked mode): no search grid, no computational shortcuts, expanding-window CV skipped. The supplied hyperparameters were intended to come from training-period CV and 2025 validation, but see §7 on prior test exposure |
| Software | Python 3.13.18, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3 |
| Data SHA-256 | a13c98c2…bb891a694 (config.json hashed and written before any model was fit) |

## 2. Prediction setting, predictor eligibility and leakage checks
- **Intended prediction setting (user-stated):** the upcoming inspection date and all strictly earlier inspection dates are known at prediction time. Earlier inspection results and violation counts are assumed to be available at that time. **Actual reporting delays cannot be verified from this dataset**, so that availability assumption is untested.
- **Excluded:** Inspection ID, `lic` (entity), `date`, `split`, `fail`, and `insp_type` (per your instruction). Date enters only as `month` and `dow`.
- **Used (16 raw predictors):** month, dow, lat, lon, risk, facility, has_history, prior_n, prior_f, prior_fail_rate, prior_conditional_rate, prior_mean_viol, prev_fail_rate, prev_mean_viol, days_since_prev, recent_fail_rate.
- **History features are strictly-earlier — verified by recomputation.** From the file I recomputed strictly-earlier inspection and failure counts per entity. The stored `prior_n` / `prior_f` differ from these by a constant per entity (0 of 18,330 entities vary), and the stored value is never lower. That pattern means the file carries pre-March-2022 history that is not in the CSV, and that the current row is never included. Same-day inspections share identical history. `prev_fail_rate`, `days_since_prev`, `recent_fail_rate` match recomputation (99.9%, 99.9%, 99.7% on rows where in-file history is sufficient); the few mismatches are same-day ordering ties.
- **Unknown history ≠ zero:** 8,522 rows have no history. Their rate features stay NaN (not zero) and are handled by scikit-learn's native missing-value support; `has_history` is retained. No imputation was needed, so nothing was fitted across folds.
- **Encoders fitted on training data only** (re-fitted on train+validation for the final model): `risk` ordinal (unseen → NaN), `facility` one-hot with min_frequency 200 and unseen levels routed to an "infrequent" column. One test row has `risk = "All"` (unseen) and is handled this way.
- **Split integrity:** splits are date-only, so identical timestamps stay together; no date overlaps between periods; no Inspection ID overlap between validation and test.

## 3. Primary result — 2026 test (train+validation refit, threshold frozen from validation)
Latitude and longitude are **retained** in the frozen model, as specified. The primary results below are unchanged from the original run.

Threshold = 0.2217, chosen to maximize F1 on validation predictions of the train-only model (validation F1 0.413).

| Metric | Test | 95% entity-bootstrap CI | Validation (train-only model) |
|---|---|---|---|
| ROC-AUC | **0.667** | 0.655–0.677 | 0.673 |
| Average precision | **0.341** | 0.325–0.359 | 0.333 |
| Accuracy | 0.587 | 0.579–0.596 | 0.576 |
| Precision | 0.293 | 0.281–0.306 | 0.292 |
| Recall | 0.666 | 0.648–0.684 | 0.708 |
| F1 | 0.406 | 0.394–0.420 | 0.413 |
| Brier | 0.1576 | 0.1541–0.1608 | 0.1567 |

Confusion matrix (test, rows = actual, cols = predicted): TN 5,537 · FP 4,248 · FN 883 · TP 1,757. The threshold flags 48.3% of inspections.

**Review budget (prespecified: top 10% of scored inspections, K = 1,243; ties by score then Inspection ID):** precision **0.404** (CI 0.377–0.433) vs prevalence 0.212, a lift of 1.90. Descriptive only: top 5% = 0.452 (lift 2.13); top 20% = 0.351 (lift 1.65).

**Baselines (test):**
| Baseline | ROC-AUC | AP | Brier | Precision at top 10% |
|---|---|---|---|---|
| Constant (train+val prevalence) | 0.500 | 0.212 | 0.1677 | 0.212 (= prevalence) |
| Entity historical fail rate (`prior_fail_rate`) | 0.536 | 0.221 | 0.2100 | 0.197 |
| Training fail rate by risk category | 0.496 | 0.211 | 0.1677 | 0.211 |

The model clearly beats these baselines on ranking, but the absolute signal is modest (AUC ≈ 0.67). At the F1-optimal threshold roughly 7 in 10 flagged inspections still pass.

**Score shift from refitting (diagnostic only; no decision depended on it):** the refit model's mean test score is 0.223 vs 0.232 for the train-only model, and it flags 48.3% vs 51.2% of test rows (score correlation 0.973). The frozen threshold therefore selects slightly fewer rows after refitting. Scoring the test set with the train-only model, for this diagnostic only, gave AUC 0.658 and AP 0.330.

## 4. Robustness
- **Time (test quarters):** AUC 0.671 (Q1), 0.671 (Q2), 0.675 (Q3), 0.632 (Q4, partial, n = 1,585). Q4 is lower but has few observations; I did not test whether the drop exceeds noise.
- **Seen vs unseen entities** (seen = any inspection in train/validation): seen n = 10,334, prevalence 21.1%, AUC 0.678. Unseen n = 2,091, prevalence 21.8%, AUC **0.588**.
- **No history in file:** `has_history = 0` n = 1,523, prevalence 24.9%, AUC **0.493** (no better than chance). The model's skill comes from entities with a record.
- **Gap since previous inspection:** ≥30 days n = 8,116 (prevalence 24.2%, AUC 0.648); <30 days n = 2,786 (prevalence 10.7%, AUC 0.671).
- **Calibration (deciles, `calibration_deciles.csv`):** slope 1.01, intercept −0.05; the mean score exceeds the observed rate by 1.1 pp (0.223 vs 0.212); the largest decile gap is 3.6 pp.
- **Sensitivity (fixed hyperparameters, refit on train+val, test AUC; descriptive, not used to choose anything):** full model 0.667; drop lat/lon 0.675 (descriptive only; lat/lon remain in the frozen model); drop `prior_conditional_rate` 0.666; drop the four recent-inspection features 0.594; static-only (no history features) 0.523.
- **Permutation importance (test AUC drop, 20 repeats):** `days_since_prev` 0.085, `prev_mean_viol` 0.020, `prior_mean_viol` 0.015, `prior_fail_rate` 0.010, `prior_n` 0.006. Grouped permutation: recent-inspection block 0.119, cumulative-history block 0.062, all history 0.166. lat/lon are slightly negative (−0.002 as a group). Importance is predictive reliance, not causation, and correlated history features share credit, so single-feature numbers understate their blocks.

## 5. Key findings and caveats
1. **Unseen establishments: weaker performance.** For entities with no inspection in the training or validation period, test AUC is **0.588** (n = 2,091, prevalence 21.8%), against 0.678 for seen entities (n = 10,334). Performance on new establishments is materially lower than the headline figure.
2. **Establishments without historical records: no demonstrated skill.** For inspections with `has_history = 0` (first known inspection), test AUC is **0.493** (n = 1,523, prevalence 24.9%), no better than chance. The model's ranking ability comes from establishments that have a recorded history. Headline metrics should not be read as applying to new or unrecorded establishments.
3. **`days_since_prev` may proxy inspection type and scheduling patterns.** It is by far the most important feature (permutation AUC drop 0.085). A short gap usually means a reinspection after a failure, and those fail much less often (10.7% against 24.2%). Excluding `insp_type` therefore does not remove this signal, and the feature may capture inspection scheduling patterns rather than underlying food safety risk alone. This is acknowledged as a limitation of the model, not a defect that was corrected.
4. **Reporting delay is unverified.** The result-based features (`prev_*`, `recent_fail_rate`, `prior_*`) rely on earlier outcomes being available at prediction time. This is assumed in the intended setting but cannot be checked from the data. Short-gap predictions are most exposed. Without the four recent-inspection features, test AUC falls to 0.594 (descriptive sensitivity, §4).
5. **Latitude and longitude were retained in the frozen model.** Their removal is reported only as a descriptive sensitivity analysis (§4): test AUC 0.675 without them against 0.667 with them, and their permutation importance is slightly negative. Test performance was not used to change the model, and the primary results use the original specification.

## 6. Assumptions and decisions
- `fail = 1` is taken as given; the definition of "fail" (and whether conditional passes count as pass) was not documented. `prior_conditional_rate` appears to be the rate of conditional passes among earlier non-fail inspections (it is 0 whenever all earlier inspections failed); this is inferred, not documented.
- Pre-2022 history exists in the stored history features but not in the file, so it cannot be audited.
- Choices I made that were not specified: no imputation (native NaN), `risk` ordinal and `facility` one-hot with min_frequency 200, F1 tie rule (larger threshold), 10% review budget, 1,000 bootstrap repetitions, and 10 equal-count calibration groups. All were written to `config.json` before fitting.
- Entity-level bootstrap resamples `lic` clusters in the test set with the model and threshold held fixed (seed 308).
- The test period runs only to 2026-11-25 (last date in the file), so Q4 is partial.

## 7. Test-exposure and limitations disclosure
- **The 2026 test period is not a completely untouched holdout.** Per the project team, hyperparameter selection was intended to rely on training-period cross-validation and 2025 validation data, but **preliminary 2026 test results were examined during earlier project development**. The extent to which those results influenced the supplied hyperparameters or other design choices cannot be determined from this analysis. The reported 2026 test metrics may therefore be optimistic and should be read as a retrospective evaluation with prior test exposure, not as clean out-of-sample evidence.
- **Additional exposure during this run's audit** (before modeling): I looked at test-period prevalence by split and quarter, and at feature-target correlations computed on the whole file including 2026. I used the correlations only to understand direction (previous failure → lower next failure). They did not select predictors, but they did inform which domain baselines I included (I did not use a "previous inspection failed" baseline). No model setting was changed after seeing test results.
- Results are a single chronological split. Only the bootstrap captures sampling uncertainty; it does not capture model-refit variability or distribution shift. The score-shift diagnostic scored the test set with the train-only model without influencing any decision.
- The permutation-importance, subgroup and sensitivity analyses use the test set and are interpretive only.
- Changes in facility mix or enforcement practice after 2026 could limit transfer; this was not assessed.

## 8. Quality control and agent log
| Step | Status |
|---|---|
| Data audit and leakage recomputation | Executed |
| Locked-mode fit, threshold, refit, test evaluation | Executed (17 s) |
| Bootstrap, subgroups, calibration, sensitivity, permutation importance | Executed (≈55 s) |
| Independent metric recomputation (`03_verify.py`: numpy/scipy/csv only) | Executed; all test and validation metrics, the threshold, split counts, top-K flags and prediction columns matched to 1e-9 |
| Expanding-window CV and hyperparameter search | Not run (locked mode, by design) |
| Prospective validation | Not possible with this file |

Errors encountered: (1) `python3 -I` blocked the local module import (`ModuleNotFoundError`); I reran without `-I`. (2) A typo in the plotting script (`mmarkeredgecolor`) raised an `AttributeError`; fixed and rerun. (3) The PR-curve plot showed a spurious vertical segment at recall 0 (the top-ranked items include a few negatives); I clipped the zero-recall segment; the metrics are unaffected. (4) A harmless `RuntimeWarning` (divide by zero when precision+recall = 0 at the highest thresholds) in threshold search; those entries are set to F1 = 0. No human corrections were applied. Unresolved items are listed in §5–§7.

## 9. Clarifications received after the first report (2026-11-28)
The project team supplied the following; this revision records them without re-running anything.
1. Hyperparameters were intended to come from training CV and 2025 validation, but preliminary 2026 test results were seen earlier in development → disclosed in the header and §7.
2. Intended setting: upcoming inspection date and strictly earlier inspection dates are known; earlier results and violations assumed available; reporting delays unverifiable → recorded in §2 and §5.
3. `days_since_prev` may proxy inspection type and scheduling patterns → acknowledged in §5.
4. Keep latitude and longitude in the frozen model; report removal only descriptively → already how the primary model was run; wording in §3, §4 and §5 now states this explicitly.
5. Retain and emphasize findings on unseen establishments and establishments without history → now findings 1 and 2 in §5.

Revision status: report text only. The model, predictors, hyperparameters, threshold, predictions and all computed metrics are unchanged (SHA-256 of `metrics.json`, `robustness.json` and `predictions_test.csv` identical before and after this edit). The unresolved question of prior test exposure from §7 is now answered by the team as stated above; its extent remains unknown.
