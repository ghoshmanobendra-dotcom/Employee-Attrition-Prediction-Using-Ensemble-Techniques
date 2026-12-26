# Employee Attrition Prediction using Ensemble Techniques

Predicts whether an employee is likely to leave (`Attrition`: Yes/No). Gradient Boosting is the primary model, compared with Random Forest, AdaBoost and XGBoost.

## Files
| File | Purpose |
|---|---|
| `Employee_Attrition_Prediction.ipynb` | Full workflow with code, outputs and diagrams |
| `HR_Employee_Attrition.csv` | Dataset: 1,470 employees, 35 columns |

Running the notebook also saves `attrition_model.pkl`.

## How to run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn shap joblib jupyter
jupyter notebook Employee_Attrition_Prediction.ipynb
```
Choose **Run All**. In Google Colab, upload both the notebook and the CSV.

## Workflow
EDA → drop 4 uninformative columns → one-hot encoding → stratified 75/25 split and scaling → SMOTE on training data → 4 ensembles with and without SMOTE → Random Search on Gradient Boosting → threshold choice → explainability → inference.

## Test set results (saved outputs)
`xgboost`, `imbalanced-learn` and `shap` were not available when these outputs were produced. A scikit-learn histogram boosting model stood in for XGBoost, a built-in function did SMOTE, and SHAP plots were skipped. **Re-run with the libraries installed and update this table before submitting.**

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| AdaBoost + SMOTE | 0.825 | 0.880 | 0.660 | 0.525 | 0.585 | 0.864 |
| AdaBoost | 0.818 | 0.878 | 0.792 | 0.322 | 0.458 | 0.850 |
| Gradient Boosting (tuned) | 0.814 | 0.883 | 0.833 | 0.339 | 0.482 | 0.825 |
| Gradient Boosting + SMOTE | 0.803 | 0.883 | 0.735 | 0.424 | 0.538 | 0.815 |
| Random Forest + SMOTE | 0.800 | 0.875 | 0.741 | 0.339 | 0.465 | 0.810 |
| XGBoost stand-in + SMOTE | 0.797 | 0.880 | 0.778 | 0.356 | 0.488 | 0.793 |
| Gradient Boosting | 0.791 | 0.867 | 0.727 | 0.271 | 0.395 | 0.808 |
| Random Forest | 0.790 | 0.870 | 0.923 | 0.203 | 0.333 | 0.794 |
| XGBoost stand-in | 0.781 | 0.870 | 0.789 | 0.254 | 0.385 | 0.820 |

## Findings
- **AdaBoost with SMOTE** had the highest cross-validation score and was selected as the final model. It found the most leavers (recall 0.525), though it still misses almost half.
- Gradient Boosting, the primary model, improved with tuning and has higher precision but lower recall.
- Accuracy is similar for all models and is a poor guide: always predicting "No" gives about 0.84.
- `OverTime` was the most important feature by permutation importance for the final model.

## Limitations
- Only 59 leavers are in the test set, so small gaps between models are not meaningful.
- Results show association, not cause.
- Age, gender and marital status are sensitive. Check for bias before any real use, and use predictions to support employees.
