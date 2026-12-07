# AURA — Explainability

*Generated 2026-12-06T14:21:08.823470+00:00.*

Model: **xgboost** (selected by validation average precision).

## Global feature importance (mean |SHAP|)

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
- `V3`: 0.372549
- `V7`: 0.371267
- `V25`: 0.362140
- `amount_log1p`: 0.357527
- `V5`: 0.354832
- `V16`: 0.332519
- `V21`: 0.329561
- `V20`: 0.309722
- `V23`: 0.302253
- `V24`: 0.301977
- `V22`: 0.301909
- `V18`: 0.291425
- `V26`: 0.248805
- `V27`: 0.227761
- `V6`: 0.226029
- `V28`: 0.217185
- `V15`: 0.208544
- `V13`: 0.199933
- `V9`: 0.188644
- `V2`: 0.152608
- `amount_log1p_scaled`: 0.150119

Summary/beeswarm plot: `docs\reports\shap_summary.png`

## Local explanations

### Row 0
- `V4`: -2.639838 (decreases_fraud_risk)
- `V14`: -2.126651 (decreases_fraud_risk)
- `V11`: -1.944664 (decreases_fraud_risk)
- `V25`: -1.389877 (decreases_fraud_risk)
- `V10`: -1.188124 (decreases_fraud_risk)
- `V1`: -1.145861 (decreases_fraud_risk)
- `hour_of_day`: -0.608130 (decreases_fraud_risk)
- `V24`: -0.593461 (decreases_fraud_risk)

## Limitations

- Features V1-V28 are anonymised PCA components. SHAP values describe the model's reliance on those components; they do not imply original financial meanings.
- Explanations are computed on a sample of the validation window for runtime reasons.
- SHAP values are model-dependent and can be unstable for correlated features.
- No production-readiness claim.
