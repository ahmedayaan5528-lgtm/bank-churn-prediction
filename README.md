# Bank Customer Churn Prediction

Predicts which bank customers are likely to leave, and picks whom to contact with a retention offer based on expected value.

## Data
`Churn_Modelling.csv`: 10,000 customers. 20.4% churned.

## Approach
- Exploratory analysis of churn by geography, gender, age, products and activity
- Engineered features inside a scikit-learn pipeline
- Compared a baseline, logistic regression, random forest and XGBoost with 5-fold cross-validation
- Tuned XGBoost for PR-AUC and chose the decision threshold (0.33) on out-of-fold predictions
- Explained predictions with SHAP and compared results across gender and geography

## Results (test set, 2,000 customers)
| Metric | Value |
|---|---|
| ROC-AUC | 0.870 (95% bootstrap interval 0.848 to 0.889) |
| PR-AUC | 0.721 |
| Precision / recall (churners) | 0.642 / 0.629 |
| Churners in the top 20% by risk | 63% |

Assuming an offer costs 100, a retained customer is worth 1,000 and 30% of contacted churners stay, targeting at the chosen threshold gives a net value of 36,900, against -77,900 for contacting everyone.

## Limitations
- The cost, value and save-rate figures are assumptions, not real bank data.
- Recall differs by country (Germany 0.77, France 0.55, Spain 0.54).
- Gender is used as a feature, which would need a fairness review before real use.

## Run it
```
pip install -r requirements.txt
jupyter notebook bank_churn_analysis.ipynb
```
