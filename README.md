# Customer Churn Prediction
## Problem statement:
Telecommunication companies face revenue losses when customers discontinue their subscriptions. The objective of this project is to develop a machine learning classification system that identifies customers who are likely to churn based on their demographic, service, and account information. The system will help prioritize customers for retention campaigns by estimating churn probabilities and supporting cost-sensitive decisions.


# Telco Customer Churn Prediction

## Problem statement
A telecom company loses revenue whenever a customer cancels, but retention
offers cost money too, so they can't be given to everyone. This project builds
a classification model that predicts which customers are likely to churn, so
offers can be targeted at the right people.

## Business framing
- **Churn rate:** 26.5%. Always predicting "no churn" would be ~73.5% accurate
  and useless, so accuracy is not the main metric.
- **Cost of a missed churner (FN):** $446.65 = 6 months x $74.44 (average
  monthly charge of churned customers). Median tenure is 29 months, so a
  6-month horizon is a conservative assumption.
- **Cost of a wasted retention offer (FP):** $36.76 = 20% discount x 3 months
  x $61.27 (average monthly charge of retained customers).
- **Cost ratio:** about 12.2 : 1. Break-even churn probability is about 7.6%,
  so the decision threshold should be well below 0.5.
- **Sensitivity analysis:** planned at 5:1 and 20:1 (TBD).

## Dataset
Telco Customer Churn (IBM sample dataset, ~7k customers). Source: TBD (add link).

## Approach
- [ ] EDA and data audit
- [ ] Stratified train/test split
- [ ] Baselines (dummy classifier, logistic regression)
- [ ] Preprocessing pipeline (ColumnTransformer)
- [ ] Model comparison with stratified 5-fold CV
- [ ] Hyperparameter tuning
- [ ] Cost-based threshold selection
- [ ] Error analysis
- [ ] Streamlit app

## Results
TBD (results table: baseline vs. final model on the held-out test set)

## Key findings
TBD (3 plain-English findings a business person could act on)

## Project structure
data/        raw and processed data (not committed)
notebooks/   numbered analysis notebooks (00 to 05)
src/         reusable code (config, pipeline)
app/         Streamlit app (TBD)

## How to run
TBD
