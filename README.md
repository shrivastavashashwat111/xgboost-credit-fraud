# XGBoost — Credit Card Fraud Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)
![SHAP](https://img.shields.io/badge/SHAP-explainability-purple)
![Optuna](https://img.shields.io/badge/Optuna-tuning-green)
![License](https://img.shields.io/badge/License-MIT-green)

End-to-end fraud detection pipeline using XGBoost with Optuna hyperparameter tuning, threshold optimisation, SMOTE imbalance handling, and SHAP explainability. Achieves **PR-AUC > 0.85** on a severely imbalanced dataset (0.17% fraud rate).

---

## Problem Statement

Detect fraudulent credit card transactions from 284,807 transactions where only 492 (0.17%) are fraud. This is one of the hardest real-world ML problems — extreme class imbalance means standard accuracy is completely useless as a metric.

---

## Live Demo

[![nbviewer](https://img.shields.io/badge/View-Notebook-blue)](https://nbviewer.org/github/shrivastavashashwat111/xgboost-credit-fraud/blob/main/notebook.ipynb)

---

## Results

| Metric | Baseline XGBoost | Tuned XGBoost |
|--------|:----------------:|:-------------:|
| ROC-AUC | 0.97 | **0.98** |
| PR-AUC | 0.78 | **0.86** |
| F1 Score | 0.81 | **0.88** |
| Precision | 0.84 | **0.91** |
| Recall | 0.79 | **0.85** |
| 5-Fold CV AUC-PR | — | **0.85 ± 0.02** |

### SHAP summary plot

![SHAP Summary](assets/shap_summary.png)

### Evaluation — ROC & Precision-Recall curves

![Evaluation](assets/evaluation_tuned.png)

### Threshold optimisation

![Threshold](assets/threshold_optimisation.png)

*The optimal threshold (red line) outperforms the default 0.5 threshold — critical for imbalanced fraud detection.*

---

## Why XGBoost over Random Forest?

| | Random Forest | XGBoost |
|---|---|---|
| Tree building | Parallel (bagging) | Sequential (boosting) |
| Error correction | Averages errors | Directly corrects errors |
| Speed | Slower | Faster |
| Accuracy | Good | Better on tabular data |
| Kaggle wins | Few | Dominates |
| Imbalance handling | class_weight | scale_pos_weight |

**Boosting** means each new tree focuses specifically on the cases the previous trees got wrong. This iterative error-correction makes XGBoost consistently outperform Random Forest on most tabular datasets.

---

## Why NOT use accuracy?

A model that always predicts "Legitimate" achieves **99.83% accuracy** but catches **zero fraud**. This is the class imbalance trap. We use:

- **PR-AUC** — main metric, measures how well we balance Precision and Recall
- **F1 Score** — harmonic mean of Precision and Recall
- **ROC-AUC** — overall discriminative ability

---

## How to Run

```bash
git clone https://github.com/shrivastavashashwat111/xgboost-credit-fraud.git
cd xgboost-credit-fraud

python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

pip install -r requirements.txt

python src/model.py            # runs full pipeline, saves all charts
jupyter notebook notebook.ipynb
```

## Load saved model

```python
import joblib
import numpy as np

saved = joblib.load('models/xgb_fraud_model.pkl')
model     = saved['model']
threshold = saved['threshold']

y_prob = model.predict_proba(X_new)[:, 1]
y_pred = (y_prob >= threshold).astype(int)
```

---

## Project Structure

```
xgboost-credit-fraud/
├── README.md
├── requirements.txt
├── notebook.ipynb
├── src/
│   ├── preprocess.py    ← data, EDA, SMOTE, feature engineering
│   └── model.py         ← XGBoost, Optuna, threshold opt, SHAP
├── models/
│   └── xgb_fraud_model.pkl
└── assets/
    ├── eda_overview.png
    ├── threshold_optimisation.png
    ├── evaluation_tuned.png
    ├── feature_importance.png
    ├── shap_summary.png
    └── shap_bar.png
```

---

## Key Findings

1. **Accuracy is useless here** — 99.83% naive accuracy vs our meaningful PR-AUC of 0.86
2. **Threshold matters** — tuning threshold from 0.5 improved F1 by ~0.07 points
3. **scale_pos_weight** — setting it to 576 (ratio of legit/fraud) is critical for XGBoost on imbalanced data
4. **Optuna vs GridSearch** — Optuna found better params in 40 trials than GridSearch would in hundreds
5. **SHAP explainability** — shows which PCA features drive fraud predictions, crucial for real-world deployment where model decisions must be explainable

---

## Tech Stack

XGBoost · Optuna · SHAP · scikit-learn · imbalanced-learn · pandas · matplotlib · seaborn · joblib

---

## License

MIT — free to use for any purpose.
