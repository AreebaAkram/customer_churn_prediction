# Experiment Log

Rule: log cross-validation / validation results only. The test set is
evaluated once, at the very end.

| # | Model | Setup (features, CV, class_weight, params)                | ROC-AUC | Accuracy | Precision | Recall |  F1   | r2 |
|---|-------|-----------------------------------------------------------|---------|----------|-----------|--------|-------|-------|
| 1 |Dummy Classifier    | most_frequent, 5-fold stratified CV on train | 0.5000  | 0.7346   | 0.0000    | 0.0000 | 0.0   | -0.3612 |
| 2 |Logistic Regression | 3 features, 5-fold stratified CV on train    | 0.8107  | 0.7916   | 0.6535    | 0.4575 | 0.5381 | -0.0689 |
| 3 |Logistic Regression | all 19 features, preprocessing pipeline, 5-fold stratified CV on train | 0.8462 | 0.8021 | 0.6529 | 0.5431 | 0.5923 | -0.0152 |