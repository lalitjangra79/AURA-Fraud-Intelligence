# AURA — Threshold analysis (validation only)

*Generated 2026-12-06T14:21:08.823470+00:00.*

## Cost assumptions (illustrative, configurable)

- False negative (missed fraud) cost: **100**
- False positive (false alarm) cost: **1**
- Ratio FN/FP: **100**
- These are not real banking costs; re-state them for deployment.

## Selected thresholds

| Strategy | Threshold | Precision | Recall | F1 | FP | FN | Expected cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 0.5 | 0.500000 | 0.9348 | 0.7544 | 0.8350 | 3 | 14 | n/a |
| F1-optimal | 0.449000 | 0.9348 | 0.7544 | 0.8350 | 3 | 14 | n/a |
| Cost-sensitive | 0.449000 | 0.9348 | 0.7544 | 0.8350 | 3 | 14 | n/a |

## Operating threshold

The frozen operating threshold is **0.449000** (cost-sensitive strategy).
It was selected on validation predictions only; no test label was used.

## Precision-recall curve

Precision-recall curve points are stored in `phase6_optimization.json` under `threshold_selection.precision_recall_curve`.

## Limitations

- Thresholds depend on the validation window, which contains few positives.
- Cost assumptions are illustrative.
