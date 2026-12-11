---
name: temporal-random-forest
description: Build, validate, reproduce and interpret Random Forest classifiers for time-dependent data. Use only when explicitly invoked.
---

# Objective
Develop a reproducible Random Forest classification workflow. Accept dataset details, target, timestamp, entity identifier, eligible predictors, split boundaries and execution mode separately.

## 1. Audit data
- Identify observation unit, target classes and prediction time.
- Check missingness, duplicates, class balance and repeated entities.
- Confirm predictor availability at prediction time; exclude identifiers and outcome-derived variables.
- Construct historical features using strictly earlier timestamps. Distinguish unknown history from zero. Flag unverified reporting delays.

## 2. Validation and preprocessing
- Use chronological training, validation and test periods; keep identical timestamps together.
- Use expanding-window cross-validation within training data for tuning.
- Fit imputation, encoding and any transformations separately within each training fold. Handle unseen categories.
- Record dates, sample counts, prevalence, random seed and software versions.

## 3. Model development
- Compare constant and meaningful domain baselines.
- Tune candidate features per split and minimum leaf size; use enough trees for stable estimates.
- Compare mean fold ROC-AUC and variability on common splits. Report the search grid and computational shortcuts.
- Select hyperparameters without consulting test outcomes.
- In locked evaluation mode, use supplied frozen hyperparameters and skip tuning. Flag prior exposure to test results.

## 4. Final evaluation
- Fit on training data and select a classification threshold using validation predictions and a declared objective, such as F1.
- Refit on training plus validation data and apply the frozen threshold to test scores. Disclose possible score shifts after refitting.
- Report ROC-AUC, average precision, accuracy, precision, recall, F1, confusion matrix and Brier score.
- Compare precision at a prespecified inspection or review budget against prevalence. Use a deterministic tie rule.
- Save observation identifiers, actual labels, scores and predictions; independently recompute metrics.

## 5. Robustness and interpretation
- Estimate uncertainty with entity-level bootstrap resampling for repeated observations; state repetitions and seed.
- Compare performance across time periods and seen versus unseen entities. Define each subgroup and report sample sizes and prevalence.
- Test sensitivity to questionable predictors without selecting a model based on test results.
- Compare predicted probabilities with observed rates using calibration groups.
- Compute permutation importance on reserved evaluation data; discuss correlated predictors and avoid causal claims.

## 6. Deliverables and quality control
- Save executable code, configuration, metrics, predictions, ROC/PR curves and feature importance.
- Report methodology, tuning or frozen settings, results, practical implications and limitations.
- Record agent actions, actual execution status, errors, human corrections and unresolved assumptions.
- Never invent results or describe an unexecuted check as passed. Distinguish retrospective evaluation from prospective evidence.
- Do not modify the model in response to test performance. If a correction is essential, disclose it and the resulting test exposure.
