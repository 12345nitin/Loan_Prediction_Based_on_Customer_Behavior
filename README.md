# Loan Prediction Based on Customer Behavior

A binary classification project that predicts whether a loan applicant is a **risky borrower** (`Risk_Flag = 1`) or not, using demographic, financial, and employment-related attributes.

## Overview

The notebook walks through the full ML workflow: data loading, cleaning, encoding, feature engineering, statistical feature selection, class balancing with SMOTE, and comparison of six classification models.

## Dataset

| File                            | Rows   | Description                            |
|---------------------------------|--------|----------------------------------------|
| `Training Data.csv`             | 252,000| Labeled applicants (13 columns)        |
| `Test Data.csv`                 | 28,000 | Unlabeled applicants                   |
| `Sample Prediction Dataset.csv` | 28,000 | `risk_flag` values used as test labels |

**Features:** `Income`, `Age`, `Experience`, `Married/Single`, `House_Ownership`, `Car_Ownership`, `Profession` (51 unique), `CITY` (317), `STATE` (29), `CURRENT_JOB_YRS`, `CURRENT_HOUSE_YRS`

**Target:** `Risk_Flag` (0 = not risky, 1 = risky). No missing values in the training data.

**Class imbalance:** about 87.7% class 0 vs 12.3% class 1 (221,004 vs 30,996 rows).

## Pipeline

1. **Cleaning**: dropped the unique `Id` column.
2. **Encoding**
   - Binary mapping: `Married/Single` (single=0, married=1), `Car_Ownership` (no=0, yes=1)
   - Ordinal mapping: `House_Ownership` (rented=0, owned=1, norent_noown=2)
   - `LabelEncoder`: `Profession`, `CITY`, `STATE`
3. **Feature engineering**
   - `Income_per_Age = Income / Age`
   - `Job_Stability = CURRENT_JOB_YRS / Experience` (zero experience replaced with 1)
   - `Income_per_Experience = Income / Experience`
4. **Feature selection**: chi-square test of independence against `Risk_Flag` (α = 0.05). `CURRENT_HOUSE_YRS` (p = 0.19) was dropped; all other features were kept.
5. **Balancing**: SMOTE (`random_state=42`) applied to the training set, giving 221,004 samples per class.
6. **Scaling**: `StandardScaler` fit on the training data and applied to the test data.
7. **Modeling**: six classifiers trained and evaluated on the 28,000-row test set.

## Results

| Model                     | Accuracy | Precision | Recall | F1 score|
|---------------------------|----------|-----------|--------|---------|
| Logistic Regression       | 85.84%   | 0.14      | 0.02   | 0.03    |
| Linear SVM                | 85.81%   | 0.14      | 0.02   | 0.04    |
| Random Forest (100 trees) | 83.04%   | 0.13      | 0.06   | 0.08    |
| Random Forest (200 trees) | 82.43%   | 0.12      | o.05   | 0.08    |
| XGBoost                   | 80.41%   | 0.12      | 0.09   | 0.10    |
| KNN (k=5)                 | 78.79%   | 0.13      | 0.12   | 0.13    |
| Decision Tree             | 66.17%   | 0.13      | 0.28   | 0.17    |

### Interpretation

Accuracy is misleading here. Every model has a macro-average F1 of roughly 0.50 and class-1 F1 below 0.20, meaning none predicts risky borrowers meaningfully better than chance. The high accuracy of Logistic Regression and SVM comes from mostly predicting the majority class. Because the goal is to catch risky borrowers, **recall and F1 on class 1** (or PR-AUC) are the metrics that matter.

Two likely causes worth investigating:
- **Test labels:** `Sample Prediction Dataset.csv` looks like a sample submission file rather than ground truth. If so, the labels may be placeholders, which would explain near-random performance regardless of model. Validating on a held-out split of `Training Data.csv` would give a trustworthy estimate.
- **Weak signal:** the target appears only weakly related to the available features.

## Suggested Improvements

- Evaluate with a stratified train/validation split from the labeled training data.
- Apply SMOTE only inside the training fold (e.g., with `imblearn.pipeline.Pipeline`) to avoid leakage into validation.
- Replace `LabelEncoder` on `CITY`/`STATE`/`Profession` with target or frequency encoding; label encoding imposes a false ordering.
- Fit encoders on train and apply the same mapping to test (the notebook refits `LabelEncoder` on test data, which can produce inconsistent codes between train and test).
- Use class weights or threshold tuning instead of or alongside SMOTE.
- Tune hyperparameters and report ROC-AUC / PR-AUC.

## Tech Stack

Python, pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, SciPy, Matplotlib, Seaborn

## Getting Started

```bash
git clone <your-repo-url>
cd Loan_Prediction_Based_on_Customer_Behavior
pip install numpy pandas seaborn matplotlib scikit-learn imbalanced-learn xgboost scipy
jupyter notebook lone_prediction.ipynb
```

Place `Training Data.csv`, `Test Data.csv`, and `Sample Prediction Dataset.csv` in the project root and update the file paths in the notebook (it currently reads from `/content/`, the Google Colab default).

## Project Structure

```
Loan_Prediction_Based_on_Customer_Behavior/
├── lone_prediction.ipynb
├── Training Data.csv
├── Test Data.csv
├── Sample Prediction Dataset.csv
└── README.md
```

## Author

Nitin
