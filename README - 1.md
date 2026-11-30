# Telco Customer Churn Prediction: Cost-Optimized Retention Targeting

A machine learning project that predicts which telecom customers are likely to cancel, and chooses the decision threshold using an explicit business cost model instead of the default 0.5.

**Headline result (held-out test set, 1,409 customers):** at the cost-optimized threshold of 0.07, the model catches **97.6%** of churners (365 of 374) and cuts the *estimated* retention cost by **66.5%** compared with the default 0.5 threshold and by **31.7%** compared with offering every customer a retention discount. Costs are based on stated assumptions (see below), not real company data.

---

## Results at a glance (test set)

| Strategy | Recall | Precision | Estimated cost | Cost per customer |
|---|---|---|---|---|
| Flag nobody | 0.0% | n/a | $167,047 | $118.56 |
| Flag everyone (offer all) | 100.0% | 26.5% | $38,047 | $27.00 |
| Model, default threshold (0.5) | 55.9% | 65.7% | $77,704 | $55.15 |
| **Model, tuned threshold (0.07)** | **97.6%** | 37.9% | **$26,002** | **$18.45** |

Other test metrics: ROC-AUC 0.842, PR-AUC 0.634, F1 0.546 at the 0.07 threshold.
Confusion matrix at 0.07: TN 437, FP 598, FN 9, TP 365.

The test set was used **once**, after the model, settings and threshold were frozen.

---

## Business problem and cost assumptions

Only about 26.5% of customers churn, so a model that always predicts "stays" is 73.5% accurate and completely useless. Accuracy is therefore not the main metric. Models are compared with ROC-AUC and PR-AUC, and the final decision threshold is chosen by business cost.

| Mistake | Assumed cost | Reasoning |
|---|---|---|
| Missed churner (false negative) | **$446.65** | 6 months of lost revenue x $74.44 (average monthly charge of churned customers) |
| Wasted retention offer (false positive) | **$36.76** | 20% discount x 3 months x $61.27 (average monthly charge of retained customers) |

The cost ratio is about **12.2 : 1**, which gives a break-even churn probability of about 7.6%. The median customer tenure is 29 months, so the 6-month horizon is a conservative assumption.

---

## Dataset

Telco Customer Churn (IBM sample dataset, widely available on Kaggle): 7,043 customers, 19 feature columns plus the `Churn` target.
<!-- TODO: add the dataset download link here -->

Data audit highlights:
- `TotalCharges` was stored as text. 11 values were blank strings, and all 11 belong to customers with tenure 0 (brand-new customers who have not been billed yet), so they were filled with 0.
- No duplicate rows and no other missing values.
- `gender` showed no signal (26.9% vs 26.2% churn), which is within random noise.

---

## Approach

1. **Audit and EDA:** dtype checks, churn rate by category, numeric distributions, overlap between tenure, `MonthlyCharges` and `TotalCharges`.
2. **Split:** stratified 80/20 split (`random_state=42`): 5,634 training and 1,409 test customers, with the same churn rate in both.
3. **Baselines:** a majority-class dummy and a 3-feature logistic regression.
4. **Preprocessing pipeline:** a `ColumnTransformer` with numeric imputation and scaling, and categorical imputation and one-hot encoding (`handle_unknown="ignore"`), producing 45 features, wrapped in a `Pipeline` with the model.
5. **Model comparison:** Logistic Regression, Random Forest and SVM, each with and without `class_weight="balanced"`, using stratified 5-fold cross-validation.
6. **Tuning:** `GridSearchCV` over the whole pipeline, scored on PR-AUC.
7. **Threshold selection:** out-of-fold predicted probabilities on the training set, a sweep from 0.01 to 0.99, and the threshold that minimizes the cost model.
8. **Error analysis:** who the model misses, who it wrongly flags, and which features drive its predictions.
9. **Final test evaluation:** done once.

### How data leakage was avoided
- The train/test split happens first, and the test set stays untouched until the final evaluation.
- Imputation, scaling and encoding live inside the pipeline, so they are fitted only on each cross-validation training fold.
- Hyperparameters are chosen by cross-validation on the training set only.
- The threshold is chosen from out-of-fold predictions on the training set, never from the test set.

---

## Model comparison (5-fold stratified CV on the training set)

| Model | ROC-AUC | PR-AUC | Recall at 0.5 | Precision at 0.5 |
|---|---|---|---|---|
| Dummy (majority class) | 0.500 | 0.265 | 0.000 | 0.000 |
| Logistic Regression, 3 features | 0.811 | 0.609 | 0.458 | 0.654 |
| Logistic Regression, full pipeline | 0.846 | 0.662 | 0.543 | 0.653 |
| Random Forest (default) | 0.821 | 0.614 | 0.482 | 0.634 |
| SVM (default) | 0.800 | 0.637 | 0.498 | 0.677 |
| Random Forest (tuned) | 0.847 | 0.663 | 0.500 | 0.681 |

- **Tuning:** the best Logistic Regression setting (`C=1`) is the default, so tuning changed nothing there. Random Forest gained a lot (`max_depth=10`, `min_samples_leaf=10`), because default trees overfit. A second, wider search for `min_samples_leaf` found no meaningful improvement (0.6633 vs 0.6630).
- **Model choice:** tuned Random Forest and Logistic Regression are tied within fold-to-fold noise (PR-AUC std is about 0.02). **Logistic Regression was selected** because it is simpler, its coefficients are easy to explain, and the threshold analysis showed no meaningful cost difference.
- **`class_weight="balanced"`** raised recall (Logistic Regression: 54% to 80%) and lowered precision without changing the AUCs. This is the same effect as lowering the cutoff, so it was left out in favour of explicit threshold tuning.

---

## Threshold selection (out-of-fold, training set)

| Strategy | Recall | Precision | Estimated cost |
|---|---|---|---|
| Default threshold (0.5) | 54.3% | 65.3% | $320,942 |
| **Tuned threshold (0.07)** | **96.3%** | 37.5% | **$112,863** |
| Flag everyone | 100.0% | 26.5% | $152,150 |
| Flag nobody | 0.0% | n/a | $667,742 |

All thresholds from 0.06 to 0.08 cost within 1% of the minimum, so the cost curve is flat there, and 0.07 sits in the middle of that range. The default 0.5 threshold is more than twice as expensive as simply offering everyone a discount.

---

## Error analysis (training, out-of-fold, threshold 0.07)

- **Missed churners (55) look like loyal customers:** median tenure 54 months (vs 9 for caught churners), 89% on one- or two-year contracts, and 71% paying automatically. Their reasons for leaving are probably not in the data.
- **Wasted offers (2,402) look like churners:** 72% are month-to-month, 50% are on fiber optic and 37% pay by electronic check, with a median tenure of 22 months (vs 58 for correct stayers). The model cannot separate them cheaply, and they are the price of catching 96% of churners. They account for about $88k of the $113k cost.
- **Model drivers (Logistic Regression coefficients):** churn risk rises with fiber optic, month-to-month contracts, streaming services and electronic check, and falls with longer tenure, two-year contracts and DSL. Coefficients for `TotalCharges` and `MonthlyCharges` are not interpreted, because they overlap heavily with tenure.

---

## Key findings for the business

1. **Contract type is the biggest lever.** Month-to-month customers churn at 42.7%, against 11.3% on one-year and 2.8% on two-year contracts. Offer incentives to move month-to-month customers onto longer plans.
2. **New customers are the highest risk.** Half of all churners leave within about 10 months (median tenure 10 vs 38 for stayers), and tenure is the strongest predictor. Invest in onboarding and first-year retention.
3. **Fiber optic and electronic-check customers churn the most.** Fiber churns at 41.9% vs 19.0% for DSL, and electronic-check payers churn at 45.3% vs 15 to 17% for automatic payment. Investigate fiber service and pricing, and encourage auto-pay sign-ups.

---

## Limitations

- **The cost model is an assumption, not real company data.** It also treats a retention offer given to a true churner as free and always successful. Real offers cost money and sometimes fail, so the true best threshold is probably higher than 0.07. A sensitivity analysis over the cost ratio would be a natural next step.
- **The threshold was selected on the same out-of-fold predictions its cost is measured on**, which makes the training estimate slightly optimistic. The test set provides the independent check.
- **Test recall (97.6%) is slightly higher than the cross-validation estimate (96.3%).** With only 374 churners in the test set, a gap like this is within random variation, so expect about 96% in practice. Test ROC-AUC (0.842) was slightly lower than the CV figure (0.846).
- **The model flags about 68% of customers** at a precision of 38%. This assumes the business can contact that many customers.
- **Single snapshot dataset.** There is no time dimension, and the features are limited to account and billing information.

---

## Repository structure

```
.
├── app/
│   └── app.py                  # Streamlit demo
├── data/
│   ├── Customer-Churn.csv      # raw data (download separately)
│   └── processed/              # train.csv and test.csv (created by the split notebook)
├── models/
│   └── churn_lr_pipeline.joblib  # final trained pipeline
├── notebooks/                  # numbered, run in order (see below)
├── results/                    # CV results, threshold cost curves, final test metrics
├── src/
│   └── config.py               # cost constants (COST_FN, COST_FP) and THRESHOLD
├── requirements.txt
└── README.md
```

Notebooks, in order: EDA and data audit, split and baselines, preprocessing and model comparison, tuning and cost-based threshold selection, error analysis, final test evaluation.

---

## How to run

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install -r requirements.txt
```

1. Download the dataset and save it as `data/Customer-Churn.csv`.
2. Run the notebooks in `notebooks/` in numbered order. The split notebook creates `data/processed/train.csv` and `test.csv`, and the tuning notebook saves the final model to `models/`.
3. Launch the demo from the repository root:

```bash
streamlit run app/app.py
```

The notebooks were developed with Python 3.13, and some cells rely on pandas 3 string-dtype behaviour, so install the pinned versions in `requirements.txt`. Saved scikit-learn models may not load under a different scikit-learn version.

---

## Streamlit app

The app takes key customer attributes (for example contract type, tenure, monthly charges, internet service and payment method), fills the remaining fields with typical training values, and returns the predicted churn probability and whether the customer would be flagged for a retention offer at the 0.07 threshold.

<!-- TODO: add an app screenshot here, or a live link if you deploy it -->

---

## Possible next steps

- Sensitivity analysis on the cost ratio and on the success rate of retention offers.
- Check how well-calibrated the predicted probabilities are.
- Try gradient boosting and SHAP explanations.
- Deploy the app publicly.

---

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib, Streamlit.
