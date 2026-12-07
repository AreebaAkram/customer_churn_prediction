# Experiment Log

log cross-validation / validation results only. The test set is evaluated once, at the very end.

| # | Model | Setup (features, CV, class_weight, params)                | ROC-AUC | Accuracy | Precision | Recall |  F1   | PR-AUC |
|---|-------|-----------------------------------------------------------|---------|----------|-----------|--------|-------|--------|
| 1 |Dummy Classifier    | most_frequent, 5-fold stratified CV on train | 0.5000  | 0.7346   | 0.0000    | 0.0000 | 0.0   | 0.2654 |
| 2 |Logistic Regression | 3 features, 5-fold stratified CV on train    | 0.8107  | 0.7916   | 0.6535    | 0.4575 | 0.5381 | 0.6091 |
| 3 |Logistic Regression | all 19 features, preprocessing pipeline, 5-fold stratified CV on train | 0.8462 | 0.8021 | 0.6529 | 0.5431 | 0.5923 | 0.6617 |
| 4 |Logistic Regression (Balanced) | 0.8462 | 0.8021 |	0.6529 | 0.5431 | 0.5923 | 0.6617 | 
| 5 |Random Forest |0.8214 | 0.7884 | 0.6339 |	0.4823 | 0.5473  | 0.6143 |
| 6 |Random Forest (Balanced) |0.8233 |	0.7748 | 0.5659 | 0.6468 | 0.6035 | 0.6080 |
| 7 |SVC | 0.7998 | 0.8035 | 0.6772 | 0.4977 | 0.5735 | 0.6374 |
| 8 |SVC (Balanced) | 0.8270 | 0.7506 | 0.5200 | 0.7813 | 0.6242 | 0.6066 |
| 9 | Logistic Regression (Tuned) | 0.8462 | 0.8021 | 0.6529 | 0.5431 | 0.5923 | 0.6617	|
| 10 | Random Forest (Tuned) | 0.8474 | 0.8048 | 0.6811 | 0.4997 | 0.5760 | 0.6630 |


