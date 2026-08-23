# Fraud Detection Pipeline — Project 2 (DecodeLabs Data Science Internship)

A supervised learning pipeline that classifies credit card transactions as fraudulent or legitimate on a highly imbalanced dataset, built as Project 2 of the DecodeLabs Data Science Internship (Batch 2026).

## Overview

Financial fraud datasets are extremely imbalanced — in this dataset, fraudulent transactions make up only **0.17%** of all records. A model that predicts "legitimate" for every transaction would score ~99.8% accuracy while catching zero fraud, which is why this project deliberately avoids Accuracy as an evaluation metric and instead relies on **Precision, Recall, and ROC-AUC**.

The pipeline covers the full supervised learning workflow: stratified train/test splitting, leakage-free SMOTE resampling, model training and hyperparameter tuning for two classifiers, and evaluation on an untouched, still-imbalanced test set.

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Kaggle) — 284,807 transactions made by European cardholders, with 492 labeled as fraud (0.173%). Features `V1`–`V28` are PCA-anonymized for confidentiality; `Time` and `Amount` are the only original, unmodified features. Target column: `Class` (0 = legitimate, 1 = fraud).

*Not included in this repo due to file size — download it directly from Kaggle and place `creditcard.csv` in the project root before running the notebook.*

## Pipeline Steps

1. **Load & Inspect** — check class distribution, missing values, and duplicate rows (1,081 duplicates found and removed prior to splitting).
2. **Train/Test Split** — stratified 80/20 split performed *before* any resampling, preserving the ~0.17% fraud ratio in both sets.
3. **Pipeline Construction** — two `imblearn.pipeline.Pipeline` objects:
   - Logistic Regression: `StandardScaler` → `SMOTE` → `LogisticRegression`
   - Random Forest: `SMOTE` → `RandomForestClassifier` (no scaler needed — tree splits are scale-invariant)
4. **Hyperparameter Tuning** — `GridSearchCV` (scoring = `roc_auc`) tunes both `SMOTE`'s `k_neighbors` and each model's own hyperparameters together, ensuring resampling is re-applied safely within every cross-validation fold with zero data leakage.
5. **Final Evaluation** — both models evaluated on the untouched, imbalanced test set using `classification_report`, `roc_auc_score`, and `confusion_matrix`.

## Key Design Decisions

- **`imblearn.pipeline.Pipeline` over `sklearn.pipeline.Pipeline`** — required because SMOTE changes row counts (`X` and `y` together), which standard scikit-learn pipelines don't support.
- **SMOTE applied only to the training fold, never to test data** — prevents synthetic fraud examples generated from test-set information leaking into evaluation.
- **Accuracy discarded as a metric** — Precision, Recall, and ROC-AUC are reported instead, since Accuracy is misleading on a 99.8/0.2 class split.
- **Duplicate rows removed before splitting** — prevents identical transactions from appearing in both train and test sets.

## Results

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| ROC-AUC | 0.9626 | 0.9448 |
| Fraud Precision | 0.05 | 0.89 |
| Fraud Recall | 0.87 | 0.78 |
| Fraud F1-score | 0.10 | 0.83 |
| False Positives | 1,482 | 9 |
| False Negatives | 12 | 21 |

**Random Forest was selected as the final model.** While Logistic Regression achieved a marginally higher ROC-AUC and recall, it produced 1,482 false positives — an operationally unworkable rate for a real payment system. Random Forest's far higher precision (89% vs 5%) and F1-score (0.83 vs 0.10) make it the more deployable model, catching the large majority of fraud while keeping false alarms minimal.

*Note: Random Forest's hyperparameters were tuned on a stratified subsample for compute efficiency, but the final reported model was refit on the full training set to ensure a fair comparison with Logistic Regression.*

## Tech Stack

- Python, Pandas, NumPy
- Scikit-Learn (`LogisticRegression`, `RandomForestClassifier`, `GridSearchCV`, `StandardScaler`)
- Imbalanced-learn (`SMOTE`, `imblearn.pipeline.Pipeline`)

## How to Run

```bash
pip install pandas numpy scikit-learn imbalanced-learn
```

1. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the project root.
2. Open `Project2_Fraud_Detection.ipynb` and run all cells in order.

*Note: the Random Forest `GridSearchCV` step can take several minutes depending on hardware, since SMOTE roughly doubles the training set size before each fit.*

## Author

Khalid — Data Science Intern, DecodeLabs (Batch 2026)
[GitHub](https://github.com/kuforijikhalid003-wq)
