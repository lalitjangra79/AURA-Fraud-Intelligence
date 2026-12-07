# AURA — Final untouched test evaluation

*Generated 2026-12-06T14:38:19.981519+00:00 from the chronological test partition only.*

## Frozen model

- Model: **xgboost** (phase6-selected-xgboost-1)
- Bundle: `artifacts\models\phase6_selected`
- Feature count: **31**
- Frozen threshold: **0.449** (Phase 6 cost-sensitive, validation only)
- Calibration applied: **True** (training Brier 1.17402e-05 -> 0; validation Brier 0.0003831 -> 0.000299845)
- Dataset SHA-256: `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`
- Preprocessing SHA-256: `c253fb999cd16fc0193694fedf66f7ead73859994a749d64755ed8a09c4d0ba4`
- Bundle model SHA-256: `35f8f09aa9359e3e7e34d8aecec5decc2925ec19c961ceef272630ebc0ee9452`

## Test partition verification

- Rows: **56962** (expected 56962)
- Fraud cases: **75** (expected 75)
- Time range: **145248–172792 seconds**
- Verified against Phase 4 partition summary: **yes**

## Ranking metrics (threshold-free)

- Average Precision (primary): **0.740491**
- ROC-AUC: **0.879970**

## Threshold metrics at frozen threshold 0.449

- Precision: **0.890625**
- Recall / fraud detection rate: **0.760000**
- F1: **0.820144**
- Accuracy (informational only): **0.999561**
- False-positive rate: **0.000123**

## Confusion matrix

- True positives: **57**
- False positives: **7**
- True negatives: **56880**
- False negatives: **18**

## Calibration

- Test Brier (calibrated): **0.000426625**
- Test Brier (raw): **0.000487674**

## Uncertainty

- Wilson 95% CI precision: [0.7910135867310387, 0.945998866555832]
- Wilson 95% CI recall/fraud detection rate: [0.6522123385089702, 0.8424512633999708]
- Wilson 95% CI false-positive rate: [5.9608241745134316e-05, 0.0002540003877494445]
- Bootstrap 95% CI average precision: [0.6334069724540928, 0.8315409890781077]
- Bootstrap 95% CI ROC-AUC: [0.8280178034395951, 0.9240268058531482]
- Bootstrap 95% CI F1: [0.7454517221908527, 0.8831319842947749]
- Bootstrap replicates used: 1000

The test partition contains only 75 fraud cases, so intervals are wide and small differences should not be overinterpreted.

## Comparison with validation (labelled separately)

- Phase 5 XGBoost validation: AP 0.7760915202238409, precision 0.6056338028169014, recall 0.7543859649122807, F1 0.671875, FP 28, FN 14
- Phase 6 selected model validation at threshold 0.449: AP 0.733913645376309, precision 0.9347826086956522, recall 0.7543859649122807, F1 0.8349514563106796, FP 3, FN 14
- Final test (this report): AP 0.740491, precision 0.890625, recall 0.760000, F1 0.820144, FP 7, FN 18

Validation and test metrics are different partitions and must not be conflated.

## Artifacts

- report_json: `docs\reports\final_test_evaluation.json`
- report_markdown: `docs\reports\final_test_evaluation.md`
- confusion_matrix_plot: `docs\reports\final_test_confusion_matrix.png`
- precision_recall_plot: `docs\reports\final_test_precision_recall.png`
- calibration_plot: `docs\reports\final_test_calibration.png`
- predictions: `artifacts\evaluation\phase7\test_predictions.npz`
- evaluation_metadata: `artifacts\evaluation\phase7\evaluation_metadata.json`

## Limitations

- Test partition contains only 75 fraud cases; metric estimates have wide uncertainty.
- Bootstrap intervals assume row-level resampling and may be optimistic for time-ordered transactions.
- Cost assumptions are illustrative and are not real banking costs.
- PCA components V1-V28 are anonymised; metrics describe model behaviour, not original financial features.
- No production-readiness claim is made.
