
# AgriPak Farms — Low-Yield Risk Prediction

## Project Overview
This project uses Machine Learning to predict low crop yield risk.

## Dataset Information
- Total records: 50,000
- Total columns: 10
- Target column: low_yield_risk
- 0 = No low-yield risk
- 1 = Low-yield risk

## Data Cleaning
- Checked missing values: None found.
- Checked duplicate rows: None found.
- Data types were inspected and found appropriate.
- Cleaning script: src/data_cleaning.py

## Train-Test Split
- Training data: 80% (40,000 records)
- Testing data: 20% (10,000 records)
- Random state: 42
- Stratified splitting was used.

## Baseline Model
Algorithm: Logistic Regression

| Metric | Score |
|---|---:|
| Accuracy | 0.9187 |
| Precision | 0.8884 |
| Recall | 0.8780 |
| F1 Score | 0.8832 |

## Data Leakage Check
- Encoded features checked: 24
- Correlation threshold: 0.9
- Flagged features: None
- Highest absolute correlation: rainfall_mm (0.636409)

No feature exceeded the specified threshold.
This is an initial leakage sanity check, not proof that all leakage is absent.

## Requirements
- Python
- pandas
- scikit-learn

## Run Data Cleaning

```bash
python src/data_cleaning.py
