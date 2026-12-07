# AURA — Phase 5 model comparison

*Generated 2026-12-06T13:10:43.423200+00:00 from validation-partition predictions only.*

## Selection rule

- Primary metric: **average_precision** (validation PR-AUC).
- Decision threshold for precision/recall/F1: **0.5**.
- Dataset SHA-256: `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.
- Preprocessing fingerprint: `c253fb999cd16fc0193694fedf66f7ead73859994a749d64755ed8a09c4d0ba4`.
- The test partition was **not scored**; no test label influenced training, tuning or selection.

## Results

| Model | AP | ROC-AUC | Precision | Recall | F1 | FP | FN | Train (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| xgboost | 0.7761 | 0.9740 | 0.6056 | 0.7544 | 0.6719 | 28 | 14 | 12.2 |
| random_forest | 0.7610 | 0.9689 | 0.9512 | 0.6842 | 0.7959 | 2 | 18 | 106.0 |
| logistic_regression | 0.7604 | 0.9718 | 0.0227 | 0.8947 | 0.0443 | 2194 | 6 | 2.8 |

## Outcome

- Best by validation average precision: **xgboost**.
- xgboost has the highest validation average precision (0.7761 vs 0.7610). This is a validation-window comparison, not a test result and not a production claim.

## Why PR-AUC, not accuracy

Fraud is ~0.17 % of rows. A constant "legitimate" prediction already scores about 99.8 % accuracy while catching nothing, so accuracy cannot separate a useful model from a useless one. PR-AUC only rises when frauds are ranked above legitimate transactions, which is the decision the system actually makes. ROC-AUC is reported for reference but stays optimistic under this prevalence.

## Imbalance handling

- `logistic_regression`: class_weight='balanced'
- `random_forest`: class_weight='balanced_subsample'
- `xgboost`: scale_pos_weight = n_negative / n_positive from training labels
- `resampling`: none (no SMOTE in this phase)

## Limitations

- Metrics describe one short capture window: validation has few positives, so differences between candidates carry sampling noise.
- The threshold is fixed at 0.5 for this comparison; it is not tuned here and is not an operating point.
- Models use anonymised PCA components, so no result supports a business rule about why a transaction was flagged.
- Nothing in this report demonstrates production readiness.
