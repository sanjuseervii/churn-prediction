# Telecom Customer Churn Prediction

Predicting which telecom customers are likely to leave, with a focus on catching as many churners as possible (recall) while keeping the cost of false alarms visible.

**Tools:** Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn

## Data

[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) sample dataset: 7,043 customers, 21 columns (contract, services, billing, demographics). About 26.5% of customers churned, so the classes are moderately imbalanced.

## Key findings from EDA

- **Contract type is the strongest driver.** Month-to-month customers account for most churn; one- and two-year contracts retain far better.
- **Fiber optic customers churn more than DSL customers**, despite paying for the faster service. The data cannot say why (price, outages or support); this needs follow-up.
- **Customers without add-ons** (online security, tech support, device protection) churn more.
- **Electronic check payers churn more** than customers on automatic payment methods.
- **Customers without a partner or dependents churn more.**

These are associations in a single snapshot, not proven causes.

## Method

1. **Cleaning:** converted `TotalCharges` to numeric and dropped the 11 rows where it was blank; label-encoded binary columns, one-hot encoded the rest, min-max scaled the numeric columns.
2. **Features:** dropped `TotalCharges` (about 0.82 correlated with `tenure`). Dropped `gender` and `PhoneService` (near-zero chi-square scores) and the redundant "No internet service" dummy columns. Chi-square scores were used to guide these choices.
3. **Models:** a Random Forest baseline (class-weighted, fixed hyperparameters, not tuned) and an XGBoost classifier (`scale_pos_weight` set to the class ratio to handle imbalance).
4. **Evaluation:** 80/20 train/test split (random_state=42); test set of 1,402 customers, 321 of them churners. Reported precision, recall, F1 and ROC-AUC rather than accuracy alone.

## Results (XGBoost, held-out test set, 0.5 threshold)

| Metric | Churn class | 
|---|---|
| Recall | 0.79 |
| Precision | 0.49 |
| F1 | 0.60 |

Overall accuracy 0.76, ROC-AUC 0.85.

**How to read this:** the model finds about 4 in 5 customers who will churn, but only about half of the customers it flags actually leave. That trade-off is acceptable only if a retention offer is cheap relative to the value of keeping a customer. No cost data is available here, so the break-even point is not estimated.

A custom threshold of 0.51 was also tried. It gives essentially the same results as 0.5, so the recall comes from class weighting, not from threshold tuning.

## Limitations

- Results come from a single train/test split, so they will vary somewhat with a different split. Cross-validation would give a more reliable estimate.
- Preprocessing (scaling, and removal of 22 rows that matched another row on every feature) was applied before the split. Identical-looking rows are not necessarily duplicate customers, and removing them was not needed.
- The Random Forest baseline was not hyperparameter-tuned.
- The 0.5 threshold was not tuned on a separate validation set.
- There is no cost, revenue or time-based data, so business impact is not quantified and the model was not tested on later periods.
- The dataset is a public sample; real churn data would be larger and messier.

## Next steps

- Add 5-fold stratified cross-validation and report mean and standard deviation.
- Move preprocessing into a scikit-learn `Pipeline` so the test set is never used for fitting.
- Choose the threshold on validation data using the precision-recall curve and an assumed retention cost.
- Add SHAP or feature-importance plots for the main drivers.

## Repository contents

```
churn-prediction/
├── README.md
├── data_cleaning.py       # cleaning, EDA plots, encoding, scaling
├── model_train.py         # Random Forest, XGBoost, evaluation, ROC curve
├── observations.txt       # EDA observations and business implications
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── cleaned_telco_churn_data.csv   # output of data_cleaning.py
└── images/
```

## Run it

```
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
python data_cleaning.py
python model_train.py
```

## Author

Sanju Devi S. | [GitHub](https://github.com/sanjuseervii) | [LinkedIn](https://www.linkedin.com/in/sanju-devi-s/)
