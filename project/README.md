# Predicting Food Safety Inspection Failures and Discovering Restaurant Risk Profiles Using Statistical Learning

**STAT 432 – Final Project | Fall 2026**  
University of Illinois Urbana-Champaign

## 1. Project Overview

This project applies supervised and unsupervised statistical learning methods to Chicago food inspection data to predict inspection failures and identify historical inspection risk profiles.

The objective is to evaluate whether information available before an inspection can help identify establishments at higher risk of inspection failure and support risk-based inspection prioritization.

## 2. Research Questions

- Can historical inspection information predict future inspection failures?
- How do Logistic Regression, Random Forest, and Support Vector Machines compare in predictive performance?
- Which historical inspection characteristics contribute most to predictive performance?
- Can unsupervised learning identify meaningful inspection risk profiles?

## 3. Dataset

The dataset is obtained from the [Chicago Food Inspections Data Portal](https://data.cityofchicago.org/d/4ijn-s7e5).

The processed dataset contains 72,140 inspection records.

| Dataset | Period | Observations |
|---|---|---:|
| Training | March 2022–December 2024 | 43,694 |
| Validation | January–December 2025 | 16,021 |
| Testing | January–November 2026 | 12,425 |
| **Total** | | **72,140** |

Historical records beginning in January 2019 are used for feature engineering.

Additional dataset information is available in the [Data README](data/README.md).

## 4. Methodology

### Data Preprocessing and Exploratory Data Analysis

- Data cleaning and filtering
- Binary target variable construction
- Historical feature engineering
- Missing value analysis
- Feature distribution and correlation analysis
- Chronological data partitioning
- Data leakage prevention

### Supervised Learning

Three supervised learning algorithms are evaluated:

- Logistic Regression
- Random Forest
- Support Vector Machine with RBF kernel

Hyperparameter tuning uses six-fold time-aware cross-validation. Model selection and classification threshold selection are performed using development data, followed by evaluation on the 2026 test dataset.

Evaluation metrics include ROC-AUC, Average Precision, accuracy, precision, recall, F1-score, and risk-ranking performance.

### Unsupervised Learning

Two unsupervised learning methods are explored:

- Principal Component Analysis (PCA)
- K-means clustering

These methods are used to investigate underlying patterns in historical inspection characteristics and identify distinct inspection profiles.

### AI-Assisted Statistical Learning

A reusable AI skill is developed to guide a structured Random Forest analysis, including model evaluation, diagnostic analysis, feature importance, and interpretation.

The AI-assisted analysis is documented separately from the primary supervised model comparison.

## 5. Repository Structure

| Directory / File | Description |
|---|---|
| [code/](code/) | Python scripts for preprocessing, analysis, and modeling |
| [data/](data/) | Processed dataset and data documentation |
| [notebooks/](notebooks/) | Executed Google Colab notebooks |
| [results/](results/) | Statistical results, figures, and model evaluations |
| [presentation/](presentation/) | Final project presentation materials |
| [SKILL.md](SKILL.md) | Reusable AI statistical learning skill |
| [requirements.txt](requirements.txt) | Python dependencies |
| final-report.pdf | Final project report — pending |
| supplementary.pdf | Supplementary report — pending |

## 6. Execution Notebooks

The notebooks are organized in the following execution order.

| Notebook | Description |
|---|---|
| [01_data_preprocessing.ipynb](notebooks/01_data_preprocessing.ipynb) | Data cleaning and feature engineering |
| [02_eda.ipynb](notebooks/02_eda.ipynb) | Exploratory data analysis |
| [03_supervised_model_tuning.ipynb](notebooks/03_supervised_model_tuning.ipynb) | Supervised model hyperparameter tuning |
| [04_svm_hyperparameter_tuning.ipynb](notebooks/04_svm_hyperparameter_tuning.ipynb) | SVM hyperparameter tuning |
| [05_final_model_evaluation.ipynb](notebooks/05_final_model_evaluation.ipynb) | Final supervised model evaluation |
| [06_unsupervised_analysis.ipynb](notebooks/06_unsupervised_analysis.ipynb) | PCA and K-means clustering |

## 7. Reproducibility

Install the required Python dependencies:

`pip install -r requirements.txt`

The processed dataset is provided in the data directory. The notebooks can be executed using Google Colab with the corresponding Python scripts and dataset.

The original raw dataset is available from the Chicago Data Portal but is excluded from this repository due to its file size.

Random seed 308 is used for the main modeling experiments.

## 8. Limitations

- Historical inspection information may reflect inspection scheduling and reinspection practices.
- Predictive performance may be weaker for establishments without sufficient inspection history.
- Inspection outcomes may be influenced by factors unavailable in the dataset.
- The 2026 evaluation is retrospective rather than a completely untouched prospective evaluation.
- Predictive associations should not be interpreted as causal relationships.

## 9. Project Status

- Data preprocessing — Completed
- Exploratory data analysis — Completed
- Supervised learning — Completed
- Unsupervised learning — Completed
- AI skill analysis — Completed
- Final presentation — In progress
- Final report — In progress
- Supplementary report — In progress

## 10. References

- [City of Chicago — Food Inspections Dataset](https://data.cityofchicago.org/d/4ijn-s7e5)
- [STAT 432 — Course Website](https://teazrq.github.io/stat432rpy/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
