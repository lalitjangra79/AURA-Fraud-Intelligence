# AURA — Phase 6 optimization, threshold selection and explainability

*Generated 2026-12-06T14:21:08.823470+00:00 from validation-partition predictions only.*

## Selected model

- Model: **xgboost**
- Validation AP: **0.7873389330785364**
- Operating threshold (cost-sensitive): **0.449**
- Calibration applied: **True** (Calibrator reduces validation Brier score; calibrated probabilities are used.)

## Candidate comparison (validation only)

| Model | AP | ROC-AUC | Precision | Recall | F1 | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| xgboost | 0.7873 | 0.9801 | 0.8113 | 0.7543859649122807 | 0.7818 | 10 | 14 |
| xgboost | 0.7761 | 0.9740 | 0.6056 | 0.7543859649122807 | 0.6719 | 28 | 14 |
| random_forest | 0.7651 | 0.9660 | 0.9512 | 0.6842105263157895 | 0.7959 | 2 | 18 |
| random_forest | 0.7610 | 0.9689 | 0.9512 | 0.6842105263157895 | 0.7959 | 2 | 18 |
| logistic_regression | 0.7604 | 0.9718 | 0.0227 | 0.8947368421052632 | 0.0443 | 2194 | 6 |

## Tuning

- **random_forest**: best AP 0.7650895146918425, 8 trials, 530.5s
  - best params: `{'n_estimators': 200, 'max_depth': 12, 'min_samples_leaf': 1, 'max_features': 'sqrt'}`
- **xgboost**: best AP 0.7873389330785364, 12 trials, 160.6s
  - best params: `{'n_estimators': 500, 'max_depth': 5, 'learning_rate': 0.05, 'subsample': 0.9, 'colsample_bytree': 0.7}`

## Thresholds (validation only)

- Fixed 0.5: AP reported at threshold 0.5; see threshold_analysis.md.
- F1-optimal threshold: 0.449
- Cost-sensitive threshold: 0.449
- Operating threshold frozen: 0.449
- Cost assumptions (illustrative): FN=100, FP=1

## Explainability

- `V4`: 2.096406
- `V14`: 1.530089
- `V12`: 1.307554
- `V10`: 0.952028
- `V11`: 0.901678
- `hour_of_day`: 0.683426
- `V1`: 0.586802
- `V17`: 0.416079
- `V8`: 0.402794
- `V19`: 0.375208
- Summary plot: `docs\reports\shap_summary.png`

## Limitations

- Validation window is short and contains few positives; metric differences carry sampling noise.
- Cost assumptions are illustrative and must be replaced for real use.
- PCA components V1-V28 are anonymised; SHAP values describe model reliance on components, not original financial features.
- Test partition was not used.
- No production-readiness claim.
