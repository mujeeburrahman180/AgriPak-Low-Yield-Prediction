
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
```
## Week 2: Model Comparison and Cross-Validation

### Models Evaluated
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- K-Nearest Neighbors (KNN)

### Cross-Validation and Test Results

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | Test Accuracy | Test Precision | Test Recall | Test F1 |
|---|---|---|---|---|---:|---:|---:|---:|
| Logistic Regression | 0.9208 ± 0.0025 | 0.8935 ± 0.0033 | 0.8785 ± 0.0073 | 0.8859 ± 0.0039 | 0.9187 | 0.8884 | 0.8780 | 0.8832 |
| Decision Tree | 0.8825 ± 0.0042 | 0.8294 ± 0.0043 | 0.8363 ± 0.0119 | 0.8328 ± 0.0068 | 0.8814 | 0.8245 | 0.8400 | 0.8322 |
| Random Forest | 0.9146 ± 0.0027 | 0.8912 ± 0.0027 | 0.8613 ± 0.0089 | 0.8759 ± 0.0046 | 0.9160 | 0.8923 | 0.8643 | 0.8781 |
| Gradient Boosting | 0.9193 ± 0.0024 | 0.8886 ± 0.0062 | 0.8799 ± 0.0070 | 0.8842 ± 0.0034 | 0.9183 | 0.8872 | 0.8783 | 0.8827 |
| KNN | 0.8858 ± 0.0019 | 0.8539 ± 0.0042 | 0.8129 ± 0.0044 | 0.8329 ± 0.0028 | 0.8850 | 0.8468 | 0.8197 | 0.8330 |

### Performance Charts

#### Accuracy
![Accuracy](reports/test_accuracy_comparison.png)

#### Precision
![Precision](reports/test_precision_comparison.png)

#### Recall
![Recall](reports/test_recall_comparison.png)

#### F1 Score
![F1 Score](reports/test_f1_comparison.png)

### Selected Model: Logistic Regression

Logistic Regression was selected because it achieved the highest test accuracy (91.87%) and test F1 score (0.8832), with stable cross-validation performance.

Gradient Boosting achieved slightly higher test recall (0.8783 versus 0.8780), and may be considered if minimizing missed low-yield cases is the main priority.

### Conclusion

Logistic Regression and Gradient Boosting performed competitively. Logistic Regression provides a strong overall balance of accuracy, precision, recall, F1 score, and cross-validation stability.

### Week 2 Files
- reports/week2_model_comparison.csv
- reports/week2_model_selection.json
- reports/test_accuracy_comparison.png
- reports/test_precision_comparison.png
- reports/test_recall_comparison.png
- reports/test_f1_comparison.png
