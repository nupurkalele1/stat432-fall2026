# Data

## Data Source

The dataset used in this project is the **Chicago Food Inspections** dataset, publicly available through the City of Chicago Data Portal.

- **Source:** [Chicago Food Inspections](https://data.cityofchicago.org/d/4ijn-s7e5)
- **Provider:** City of Chicago
- **Data format:** CSV
- **Unit of observation:** Individual food inspection

## Data Files

| File | Description |
|---|---|
| `export.csv` | Original raw dataset downloaded from the Chicago Data Portal. |
| `food_model_v2.csv` | Cleaned and feature-engineered dataset used for statistical analysis and modeling. |

The original `export.csv` file is not included in this repository because its size exceeds GitHub's standard file size limit. It can be obtained from the original data source.

## Processed Dataset

The processed dataset contains 72,140 inspection records covering March 2022 through November 2026. Earlier inspection records beginning in January 2019 are used to construct historical features.

### Temporal Data Split

| Dataset | Period | Observations | Failures |
|---|---|---:|---:|
| Training | March 2022–December 2024 | 43,694 | 10,390 |
| Validation | January–December 2025 | 16,021 | 3,377 |
| Testing | January–November 2026 | 12,425 | 2,640 |
| **Total** | | **72,140** | **16,407** |

## Data Preprocessing

The preprocessing pipeline includes:

- Data cleaning and filtering.
- Binary target variable construction for inspection failure.
- Historical inspection feature engineering.
- Temporal feature extraction.
- Construction of chronological training, validation, and testing datasets.
- Exclusion of predictors that would introduce outcome leakage.

Historical predictors are constructed using inspection records from strictly earlier dates.

## Reproducibility

The preprocessing script is available at [`../code/prep_v2.py`](../code/prep_v2.py).

The corresponding execution notebook is available at [`../notebooks/01_data_preprocessing.ipynb`](../notebooks/01_data_preprocessing.ipynb).

The Chicago Food Inspections dataset is continuously updated. Downloading the raw dataset at a later date may produce different results. The processed dataset included in this repository represents the fixed dataset used for this project.
