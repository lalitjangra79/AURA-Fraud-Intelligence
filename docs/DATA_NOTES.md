# DATA_NOTES — ULB Credit Card Fraud Detection dataset

Notes on the data that every later phase (preprocessing, modelling, evaluation, serving,
monitoring) must respect. Every number in this file is a **measurement** produced by an executed
run of `notebooks/01_eda.ipynb` and `notebooks/02_statistics.ipynb` on
`data/raw/creditcard.csv`, or by `scripts/generate_reports.py`. Publisher claims are labelled as
such and are never used as measurements. Nothing here is estimated, recalled or inferred.

> ## Measurement status: COMPLETE — measured on the real dataset
>
> | Item | Value |
> | --- | --- |
> | File | `data/raw/creditcard.csv` (150,828,752 bytes) |
> | SHA-256 | `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89` |
> | Validation | `scripts/generate_reports.py` → **PASS**, 0 errors, 1 warning (`duplicate_rows`) |
> | Quality report | `docs/reports/data_quality_report.md` / `.json`, generated 2026-12-06T11:05:12Z |
> | Manifest | `data/processed/manifest.json`, generated 2026-12-06T11:05:10Z |
> | `01_eda.ipynb` | executed end to end (nbconvert, exit 0, 16/16 code cells, no stored errors) |
> | `02_statistics.ipynb` | executed end to end (nbconvert, exit 0, 11/11 code cells, no stored errors) |
> | Seed | `RANDOM_SEED = 42` (NumPy `default_rng`) for every subsample and bootstrap |
> | Figures | `docs/figures/01…08*.png`, written by the notebooks |
>
> The completed Phase 4 work must treat the values below as a *description of this file*, not as
> evidence about the future: no threshold, hyperparameter or feature decision may be taken from
> them.

---

## 1. Source, licensing and provenance

| Item | Value |
| --- | --- |
| Dataset | ULB Credit Card Fraud Detection (Machine Learning Group, Université Libre de Bruxelles) |
| Kaggle slug | `mlg-ulb/creditcardfraud` |
| URL | <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud> |
| Original publication | Dal Pozzolo, Caelen, Johnson & Bontempi, *Calibrating Probability with Undersampling for Unbalanced Classification* (IEEE SSCI, 2015); the Kaggle page cites Carcillo et al. (2018) for the extended version |
| File | `creditcard.csv`, extracted from `creditcardfraud.zip` |
| Local path | `data/raw/creditcard.csv` (git-ignored, never committed) |
| Acquisition | Manual Kaggle download, or `python scripts/download_data.py` with the optional `download` extra |
| Licence | Terms of use are set on the Kaggle page; the repository's MIT licence does not cover the data |
| Integrity pin | `python scripts/download_data.py --expect-sha256 76274b69…551a89` |

**Publisher-reported background** (Kaggle page, *not* re-measured here, and superseded by §3 for
this project): 284,807 transactions from European cardholders over two days, 492 frauds,
0.172% fraud rate, features anonymised with a PCA-style transform plus `Time` and `Amount`.

**What the source is and is not.** It is a real, labelled, publicly released snapshot of card
transactions. It is **not** a production feed: it has been pre-processed and anonymised by the
publisher, it is a single short capture window, and it carries no identifiers. Section 9 lists
what follows from that.

## 2. Schema

31 columns, one row per transaction, all numeric, no identifier and no timestamp.

| Column(s) | Type | Meaning | Notes |
| --- | --- | --- | --- |
| `Time` | `float64` (seconds) | Seconds elapsed since the first record in the file | **Not** a Unix timestamp. The absolute calendar date is unknown. |
| `V1`–`V28` | `float64` | Anonymised components from a PCA-style transform applied by the publisher | Not interpretable. Original features withheld for confidentiality. |
| `Amount` | `float64` | Transaction amount | Currency is not documented; treat as "monetary units" and never mix with real currency unlabelled. |
| `Class` | `int64` `{0, 1}` | Label: `1` = fraud, `0` = legitimate | The positive class is the target of every model. |

Measured dtypes: 30 × `float64`, 1 × `int64` (`Class`). The column contract is enforced in code
by `src/ingestion/schema.py` (`EXPECTED_COLUMNS`, `check_schema`, `schema_contract`), which is the
single source of truth for names, order and dtypes.

## 3. Measured profile

| Quantity | Measured value | Source |
| --- | ---: | --- |
| Row count | **284,807** | `01_eda.ipynb` §1, `manifest.json` |
| Column count | **31** | `01_eda.ipynb` §1, `manifest.json` |
| In-memory size | 67.4 MiB | `01_eda.ipynb` §1 |
| `Time` min / max | 0.0 s / 172,792.0 s | `02_statistics.ipynb` §3 (via manifest) |
| `Time` span | 172,792 s = **47.9978 hours ≈ 2.00 days** | `01_eda.ipynb` §1, §10 |
| Legitimate rows | **284,315** (99.8273 %) | `01_eda.ipynb` §3 |
| Fraud rows | **492** (0.172749 %) | `01_eda.ipynb` §3 |
| Imbalance | **1 fraud per 577.9 legitimate rows** | `01_eda.ipynb` §3 |
| 95 % interval on the fraud rate (Wilson) | **[0.158155 %, 0.188687 %]** | `02_statistics.ipynb` §2 |
| 95 % interval on the fraud rate (exact Clopper–Pearson) | **[0.157831 %, 0.188694 %]** | `02_statistics.ipynb` §2 |
| Relative width of the Wilson interval | 17.7 % of the estimate | `02_statistics.ipynb` §2 |
| Duplicate rows (full-row match) | **1,081 rows in 773 groups** (0.3796 % of rows); **19** of those rows are fraud | `01_eda.ipynb` §9 |
| Missing cells | **0** (0 columns with missing values) | `01_eda.ipynb` §2, §9; `manifest.json` |
| Zero-amount rows | **1,825** | `data_quality_report.md` |
| Distinct `Amount` values | 32,767 (rounded to two decimals → ties) | `01_eda.ipynb` §2 |
| Distinct `Time` values | 124,592 | `01_eda.ipynb` §2 |
| Hours with zero transactions | 0 (all 24 clock hours of the window are populated) | `01_eda.ipynb` §5 |

### Amount summaries ($1 `Amount` = one monetary unit, unknown currency)

| Statistic | Legitimate (n = 284,315) | Fraud (n = 492) | Pooled (n = 284,807) |
| --- | ---: | ---: | ---: |
| Mean | 88.2910 | 122.2113 | 88.3496 |
| Std | 250.1051 | 256.6833 | 250.1201 |
| Min | 0.0000 | 0.0000 | 0.0000 |
| q01 | 0.1200 | 0.0000 | 0.1200 |
| q05 | 0.9200 | 0.0000 | 0.9200 |
| q25 | 5.6500 | 1.0000 | 5.6000 |
| **Median (q50)** | **22.0000** | **9.2500** | **22.0000** |
| q75 | 77.0500 | 105.8900 | 77.1650 |
| q95 | 364.4090 | 640.9050 | 365.0000 |
| q99 | 1,016.9664 | 1,357.4279 | 1,017.9700 |
| Max | 25,691.1600 | 2,125.8700 | 25,691.1600 |

Source: `01_eda.ipynb` §4 and `02_statistics.ipynb` §3 (`amount_summary_by_class`). In both
classes the standard deviation exceeds the mean — the signature of a heavy right tail — so a
"mean ± 1 SD" description would be misleading.

### Distribution shape (`02_statistics.ipynb` §4)

| Column | Skewness | Excess kurtosis |
| --- | ---: | ---: |
| `Amount` | 16.9777 | 845.0926 |
| `V28` | 11.1921 | 933.3975 |
| `V8` | −8.5219 | 220.5870 |
| `V23` | −5.8751 | 440.0887 |
| `V2` | −4.6249 | 95.7731 |

Shapiro–Wilk was run on seeded 5,000-row draws (large samples reject normality almost by
construction, so these are a formality, not the reason for the test choice):
`Amount` W = 0.3765, p = 5.394e−85; `V1` W = 0.7301, p = 2.194e−67; `V2` W = 0.7853,
p = 6.157e−63; `V3` W = 0.9072, p = 5.879e−48.

## 4. Measured EDA observations

All figures below are from the executed `01_eda.ipynb` (`docs/figures/01…06`). Where a claim is a
judgement rather than a printed number it is phrased as one.

1. **Structure.** 284,807 × 31, purely numeric, no identifier column, no missing values. There is
   no card, customer, merchant or geography field, so no per-entity aggregation can be built from
   this file.
2. **Class balance.** 284,315 legitimate vs 492 fraud rows (0.172749 %). `docs/figures/01` plots
   the counts on a logarithmic axis because on a linear axis the fraud bar is invisible. Any
   accuracy figure is dominated by the majority class before a model does anything.
3. **Amounts.** Median 22.00 for legitimate vs 9.25 for fraud; means 88.29 vs 122.21 and q99
   1,016.97 vs 1,357.43. Fraud amounts are *lower* in the middle of the distribution and heavier
   in the upper tail: the fraud q75 is 105.89 against 77.05, and both classes start at 0. The
   distributions overlap heavily, which is why amount alone cannot separate them.
4. **Zero amounts are real.** 1,825 rows have `Amount` = 0; they are observations, not missing
   values, and must not be dropped or imputed.
5. **Time is a capture window.** 0 → 172,792 s (47.9978 h). `docs/figures/03` shows the volume
   cycle. Per-day table: day 0 = 144,786 transactions / 281 frauds / rate 0.0019; day 1 = 140,021
   / 211 / 0.0015. Two days is two observations: a "day effect" cannot be estimated.
6. **Fraud rate varies by clock hour.** All 24 hours are populated. Examples from the hourly
   profile: hour 0 = 7,695 transactions, 6 frauds, rate 0.0008; hour 2 = 3,328 / 57 / **0.0171**;
   hour 4 = 2,209 / 23 / 0.0104; hour 5 = 2,990 / 11 / 0.0037. Because hour-of-day is defined
   relative to the start of a two-day window and cannot be mapped to local time, these rates are
   a property of this snapshot, not a transferable rule.
7. **`V1`–`V28`.** `docs/figures/04` compares class densities; 20,000 seeded legitimate rows are
   used purely for rendering speed. The largest mean gaps are `V3` (−7.0455), `V14` (−6.9838),
   `V17` (−6.6774) and `V12` (−6.2702). A handful of components shift; most overlap. These are
   unsupervised projections published without interpretation — the numbers say *which component
   separates*, never *what it means*.
8. **Rank correlation with the label** (Spearman, all rows): `V14` −0.0646, `V4` +0.0630, `V12`
   −0.0629, `V11` +0.0601, `V10` −0.0596, `V3` −0.0593, `V2` +0.0511, `V16` −0.0499, `V9`
   −0.0495, `V7` −0.0483, `V17` −0.0443, `V1` −0.0424, `V6` −0.0384, `V21` +0.0354, `V18`
   −0.0349. With a 0.17 % positive rate these coefficients are small by construction; they rank
   features, they do not measure usefulness. The cross-correlation heatmap (`docs/figures/05`) is
   near-diagonal, consistent with orthogonal components.
9. **Outliers are informative, so they are kept.** Tukey counts: `V27` 39,163 rows outside the
   fences (13.75 %) with fraud rate **0.88 %** in the outlier band vs **0.06 %** inside it;
   `Amount` 31,904 rows (11.20 %), 0.2852 % vs 0.1586 %; `V12` 2.66 % vs 0.03 %; `V14` 3.04 % vs
   0.02 %. Fixed z-score tails are *not* enriched at the extreme: |z| > 3 = 4,076 rows (1.431 %,
   fraud 0.270 %), |z| > 5 = 1,700 rows (0.597 %, fraud 0.353 %), |z| > 10 = 407 rows (0.143 %,
   fraud **0.000 %**). Removing "outliers" would delete the signal.
10. **Duplicates exist and are preserved.** 1,081 duplicated rows in 773 full-row groups
    (0.3796 %), 19 of them fraud. With no transaction id they cannot be distinguished from genuine
    repeat payments. They are counted, never silently dropped, and the split must not let them
    straddle train and test.

## 5. Statistical results

Methods (`02_statistics.ipynb` §4): Mann–Whitney U **asymptotic** (tie-corrected — the exact
variant is invalid with the heavy ties in `Amount` and the rounded components), Cliff's delta as
the effect size, Benjamini–Hochberg FDR across the 30 tested columns, Wilson score interval plus
the exact Clopper–Pearson interval for the fraud rate, and a seeded percentile bootstrap for the
median amount difference. Cohen's d is reported for reference only.

### 5.1 Feature-level comparisons (30 features, BH-corrected)

Result line printed by the notebook: **30 features tested, 27 significant at q < 0.05, 22 with a
non-negligible effect (|δ| ≥ 0.147), 22 both significant and non-negligible.**

| Feature | Median (legit) | Median (fraud) | Cliff's δ | Magnitude | q-value |
| --- | ---: | ---: | ---: | --- | ---: |
| V14 | 0.0519 | −6.7297 | −0.8983 | large | < 0.0001 |
| V4 | −0.0224 | 4.1771 | +0.8765 | large | < 0.0001 |
| V12 | 0.1417 | −5.5025 | −0.8741 | large | < 0.0001 |
| V11 | −0.0349 | 3.5862 | +0.8362 | large | < 0.0001 |
| V10 | −0.0919 | −4.5788 | −0.8281 | large | < 0.0001 |
| V3 | 0.1822 | −5.0753 | −0.8241 | large | < 0.0001 |
| V2 | 0.0641 | 2.7179 | +0.7099 | large | < 0.0001 |
| V16 | 0.0674 | −3.5498 | −0.6943 | large | < 0.0001 |
| V9 | −0.0500 | −2.2088 | −0.6882 | large | < 0.0001 |
| V7 | 0.0411 | −3.0344 | −0.6716 | large | < 0.0001 |
| V17 | −0.0648 | −5.3029 | −0.6164 | large | < 0.0001 |
| V1 | 0.0200 | −2.3425 | −0.5898 | large | < 0.0001 |
| V6 | −0.2731 | −1.4246 | −0.5340 | large | < 0.0001 |
| V21 | −0.0298 | 0.5921 | +0.4927 | large | < 0.0001 |
| V18 | −0.0028 | −1.6643 | −0.4848 | large | < 0.0001 |
| V5 | −0.0535 | −1.5230 | −0.4191 | medium | < 0.0001 |
| V27 | 0.0012 | 0.3949 | +0.3936 | medium | < 0.0001 |
| V8 | 0.0220 | 0.6215 | +0.3157 | small | < 0.0001 |
| V19 | 0.0031 | 0.6468 | +0.3135 | small | < 0.0001 |
| V20 | −0.0626 | 0.2847 | +0.2999 | small | < 0.0001 |
| V28 | 0.0112 | 0.1463 | +0.2839 | small | < 0.0001 |
| Time | 84,711.0 | 75,568.5 | −0.1626 | small | < 0.0001 |
| V24 | 0.0411 | −0.0608 | −0.1277 | negligible | < 0.0001 |
| Amount | 22.00 | 9.25 | −0.1159 | negligible | < 0.0001 |
| V26 | −0.0522 | 0.0043 | +0.0760 | negligible | 0.0042 (p = 0.0035) |
| V23 | −0.0111 | −0.0731 | −0.0698 | negligible | 0.0086 (p = 0.0074) |
| V25 | 0.0164 | 0.0884 | +0.0651 | negligible | 0.0138 (p = 0.0125) |
| V13 | −0.0135 | −0.0656 | −0.0508 | negligible | **0.0549** (p = 0.0512) — not significant |
| V15 | 0.0483 | −0.0572 | −0.0395 | negligible | **0.1340** (p = 0.1295) — not significant |
| V22 | 0.0067 | 0.0484 | +0.0290 | negligible | **0.2664** (p = 0.2664) — not significant |

A positive δ means fraudulent values tend to be *larger*; a negative δ means legitimate values
tend to be larger. δ is a probability of superiority, so δ = 0.8983 means a random fraud row
exceeds a random legitimate row about 95 % of the time; δ = 0.1159 means about 56 %.

The notebook prints p- and q-values to four decimals, so anything below 5e−5 is displayed as
`0.0000`. Those cells are recorded above as **< 0.0001**, not as invented exact values; only the
q-values that were printed with a non-zero mantissa are quoted exactly. Magnitude bands come from
`stats.interpret_cliffs_delta` (negligible < 0.147 ≤ small < 0.33 ≤ medium < 0.474 ≤ large).

### 5.2 Fraud rate

0.172749 % with Wilson 95 % CI **[0.158155 %, 0.188687 %]** and exact Clopper–Pearson
**[0.157831 %, 0.188694 %]**; the interval width is 17.7 % of the estimate. The two methods agree
to within 0.0004 percentage points, which is the expected cross-check.

### 5.3 Amount: fraud vs legitimate

| Quantity | Measured value |
| --- | ---: |
| Median (legitimate) | 22.00 |
| Median (fraud) | 9.25 |
| Difference in medians (fraud − legitimate) | **−12.75** |
| Bootstrap 95 % CI on the difference (1,000 resamples, seeded; legitimate side is a 20,000-row seeded subsample) | **[−16.39, −2.85]** |
| Mann–Whitney U | 78,049,581.0 |
| p-value | **8.578e−06** |
| Cliff's δ (fraud > legitimate) | **−0.1159** (negligible) |

The interval excludes zero, so the difference is distinguishable from noise; the effect size is
negligible and the magnitude is about 13 monetary units on a median of 22. The legitimate side of
the bootstrap is subsampled for runtime, which is why the interval is asymmetric around the point
estimate.

### 5.4 Hour of day vs fraud

| Quantity | Measured value |
| --- | ---: |
| Chi-square statistic | 674.44 |
| Degrees of freedom | 23 |
| p-value | **1.066e−127** |
| Cramér's V | **0.0487** |
| Minimum expected cell count | 3.8 |
| Cells with expected count < 5 | 1 of 48 |

The association is statistically overwhelming and practically tiny (V ≈ 0.05). One expected cell
is below 5, so the p-value is approximate. The test also assumes independent rows, which fraud
bursts violate, so both the p-value and the effective sample size are optimistic.

## 6. Statistical significance vs practical significance

- **Significance is almost free here.** 27 of 30 features pass BH at q < 0.05 purely because
  n ≈ 285,000. `V13`, `V15` and `V22` fail, and `Time` passes with a small effect. A significant
  q-value is evidence against "no difference", not evidence of usefulness.
- **Effect size is the decision-relevant number.** 22 features combine significance with
  |δ| ≥ 0.147. The strongest are `V14` (−0.8983), `V4` (+0.8765), `V12` (−0.8741), `V11`
  (+0.8362), `V10` (−0.8281) and `V3` (−0.8241) — all "large": for each, a random fraud row
  exceeds a random legitimate row roughly 91–95 % of the time.
- **Useful but weaker:** `V2`, `V16`, `V9`, `V7`, `V17`, `V1`, `V6`, `V21`, `V18` (large but
  below 0.75), then `V5` and `V27` (medium, ≈ 0.39–0.42), then `V8`, `V19`, `V20`, `V28` and
  `Time` (small, 0.16–0.32).
- **Significant but negligible:** `V24`, `Amount`, `V26`, `V23`, `V25`. `Amount` is the clearest
  example — p = 8.6e−06 with δ = −0.116; the median difference of 12.75 units is real but small,
  and amount is far from being a standalone detector.
- **Not significant even at this sample size:** `V13` (q = 0.0549), `V15` (0.1340), `V22`
  (0.2664). Their univariate separation is indistinguishable from noise.
- **What none of this establishes:** that a feature improves a model. Univariate tests ignore
  interactions, are computed on the same rows a model would train on, and say nothing about the
  future window. Feature decisions must be re-validated in Phases 4–7.

## 7. Modelling implications (based on the measured results)

1. **Metrics.** PR-AUC (average precision) first, then precision, recall, F1 and confusion counts
   at a stated threshold. With 492 positives and a 0.1727 % rate, accuracy is meaningless and
   ROC-AUC flatters. The fraud rate itself is known to ±0.015 percentage points (Wilson), but any
   metric on a validation slice inherits a much wider interval.
2. **Splitting.** Chronological by `Time`, with the boundary values asserted. A random split can
   put a fraud burst — and one of the 773 duplicate groups — on both sides. Reserve a final test
   window and touch it once.
3. **Features.** Keep the `V` components: 22 of 30 have non-negligible univariate effects, and a
   tree ensemble can use the weaker ones jointly. Do not prune on the §5 table; re-validate.
   `log1p(Amount)` is the safer representation of a variable with skewness 16.98 and excess
   kurtosis 845.1. Hour-of-day and day-index are permitted only if validation PR-AUC justifies
   them — the window is 48 hours.
4. **Prevalence and thresholds.** With a 1 : 577.9 prior, the operating threshold is a business
   decision about the false-positive : false-negative cost ratio, chosen on validation and frozen.
   Report the prior explicitly, because a model trained under one prior is miscalibrated under
   another.
5. **Class weighting before resampling.** `Amount`'s heavy tail, the 1,825 zero amounts and the
   anonymised components all argue against synthesising minority points on invented geometry.
   Weighting is the default; any resampler must sit inside a training-fold pipeline and prove
   itself on validation PR-AUC.
6. **No outlier removal.** Fraud is enriched in the Tukey bands (`V14` 3.04 % vs 0.02 %, `V12`
   2.66 % vs 0.03 %) and absent from the |z| > 10 amount tail (0 fraud in 407 rows). Trimming
   would remove positives.
7. **Intervals, not points.** Report bootstrap or analytic intervals alongside every headline
   metric, and state the cost ratio that fixed the threshold.
8. **Explainability with a stated limit.** Because `V1`–`V28` are anonymised, an explanation is
   "which components moved this score", cross-checked against the §5 ranking. It is never a
   business cause.

## 8. Limitations and leakage precautions

### What the data cannot support

| Limitation | Consequence | Handling |
| --- | --- | --- |
| Anonymised PCA components | No business interpretation, no rule extraction, no causal claims. **`V1`–`V28` do not map to interpretable original features; naming a behaviour behind one would be fabrication.** | Explainability reports *which components* moved a score, with the limitation stated |
| No card / customer / merchant / geography id | No velocity features, no per-entity aggregation, no repeat-offender detection | Accepted limitation; the largest gap to a production system |
| 47.9978-hour window (two days) | No weekly, seasonal or trend analysis; daily effects have two observations; hour-of-day is relative to an unknown start | Time features must earn their place on validation PR-AUC |
| Unknown currency, unknown absolute dates | Amounts and times are comparable only within this file | Never label amounts with a currency; never attach a calendar date |
| 1,081 duplicate rows / 773 groups | Inflated counts if naively deduplicated or double-counted across splits | Counted, never silently dropped; the split reports its decision |
| Heavy rounding / ties (32,767 distinct amounts) | Exact non-parametric tests are invalid | Asymptotic tie-corrected tests + rank effect sizes |
| Only 492 positives | Every fraud-side statistic is noisy; fine slices (hour × amount) are unstable | Report intervals; avoid subgroup claims |
| Fraud bursts and near-duplicates | Rows are not independent, so p-values are optimistic | Treat §5 p-values as indicative, never as calibrated evidence |
| Publisher-preprocessed features | Any bias in the original transform is inherited and invisible | Documented; not correctable |

The validator (`src/ingestion/validator.py`) treats missing values, non-numeric cells, `±inf`, a
non-binary `Class`, a negative `Amount` and an empty or corrupted file as **errors**; extra
columns, duplicate rows and a non-monotonic `Time` are **warnings**. It reports and never repairs,
so the manifest always describes exactly the bytes on disk. The real file produced **0 errors and
1 warning** (`duplicate_rows`, 1,081).

### Chronological split and fit boundaries (Phase 4)

`scripts/build_features.py` implements the strategy these notes call for.

- **Chronological, never shuffled.** Rows are sorted by `Time` with a stable sort and cut into
  consecutive train/validation/test windows at 60/20/20 (`configs/split.yaml`). Section 4 shows
  why shuffling is unsafe here: fraud arrives in bursts and the file holds 773 duplicate groups,
  so a random split can place the same event — or the same transaction — on both sides of a
  boundary.
- **Boundaries snap to timestamp groups.** If the requested fraction lands mid-timestamp, the
  boundary moves forward to the first row whose `Time` is strictly larger, so one second of
  traffic is never divided between partitions. A partition can therefore differ from
  `rows x fraction` by a few rows; the actual counts are reported, never assumed.
- **Fitted on the training window only.** The single learned preprocessing parameter is the mean
  and standard deviation of `log1p(Amount)`; it is computed on train and frozen, then applied to
  validation and test (`src/preprocessing/preprocessor.py`). Validation and test cannot move it.
- **Duplicates are preserved and reported.** No row is dropped. Because exact duplicates share
  `Time`, the boundary rule keeps every duplicate group inside one partition; the measured
  cross-partition duplicate count is therefore 0.
- **Test stays untouched.** It is written out but must not influence preprocessing, feature
  selection, thresholds or hyperparameters until the final model.

Measured partitions on the validated file (Phase 4 run, fractions 0.60/0.20/0.20):

| Partition | Rows | Fraud | Fraud % | `Time` range (s) | Span (h) |
| --- | ---: | ---: | ---: | --- | ---: |
| train | 170,888 | 360 | 0.2107 % | 0 – 120,396 | 33.44 |
| validation | 56,957 | 57 | 0.1001 % | 120,397 – 145,247 | 6.90 |
| test | 56,962 | 75 | 0.1317 % | 145,248 – 172,792 | 7.65 |

The per-partition fraud rates differ (0.1001 %–0.2107 %), which is exactly why a single pooled
rate is not a sufficient description of a window. The fitted scaler is
`mean(log1p(Amount)) = 3.142309`, `std = 1.656258` over the 170,888 training rows, and the
fitted boundary is `Time = 120,396 s`.

Outputs (`data/processed/phase4/`, git-ignored): `feature_spec.json`, `preprocessor.json`,
`partition_summary.json`, and optional gzip-compressed partition CSVs. The raw file is never
modified.

### Leakage precautions for later phases

1. **Shuffled splitting.** Fraud bursts plus duplicates let a random split memorise. Split
   chronologically by `Time` and assert the boundaries.
2. **Fitting transforms on all rows.** A scaler, imputer or selector fitted on the full file has
   seen the test window. Fit on training rows only; apply to validation/test.
3. **Resampling before splitting.** SMOTE on the whole file fabricates test positives. If used at
   all, it goes inside a pipeline fitted on training folds — and this project does not use it by
   default.
4. **Duplicates across the split boundary.** A duplicated transaction on both sides is a
   memorised test example. Decide explicitly and record the rule before splitting.
5. **Time-derived features computed from the future.** An expanding-window amount deviation must
   use `shift(1)` and past rows only; a plain `groupby` over the full column leaks.
6. **Target encoding or label-derived aggregation.** Any statistic using `Class` is computed on
   training rows only.
7. **Threshold or hyperparameter selection on test.** Choose on validation, freeze, then touch
   test once.
8. **Reading this file as a selection procedure.** §5 used every row to *describe* the file.
   Choosing features from these p-values and then reporting test scores on the same rows is a
   selection leak; the decisions must be re-validated in Phases 4–7.
9. **Serving parity.** The bundle must carry the feature spec and the fitted preprocessor so
   serving cannot silently re-derive a transform.

## 9. Follow-up experiments (Phases 4–8)

1. **Chronological split with explicit boundaries.** Build train/validation/test by `Time`, assert
   monotonicity and non-overlap, and report where the 773 duplicate groups fall. Compare with the
   shuffled baseline only to demonstrate the leak, never to report a score.
2. **Threshold selection at a stated cost ratio.** Sweep the threshold on validation, pick the
   operating point from a false-positive : false-negative cost matrix, freeze it in the bundle,
   and report test precision/recall/confusion counts at that fixed point plus PR-AUC.
3. **Cost-sensitive evaluation and alert budget.** Translate the confusion matrix into expected
   cost and an analyst alert volume per day; show the cost curve rather than a single F1.
4. **Probability calibration.** Compare raw, Platt-scaled and isotonic-calibrated scores with
   Brier score, log loss and a reliability curve; check that the calibrated probabilities are
   interpretable at a 0.17 % prior.
5. **Rolling-origin temporal validation.** Replace the single split with expanding-window folds
   over the 48 hours to measure how much metric variance comes from the window rather than the
   model.
6. **Class weighting vs in-fold resampling.** Compare `class_weight`, random undersampling and
   SMOTE inside the training folds only, judged on validation PR-AUC — and report the runtime and
   stability cost of each.
7. **Drift monitoring design.** Define PSI/KS monitors for `Amount` and the `V` components, plus a
   label-delay-aware fraud-rate monitor, and prove they stay quiet on a held-out slice of the same
   file before trusting them on new data.
8. **Explainability cross-check.** Compute SHAP (or permutation importance) for the chosen model
   and compare its ranking with the §5 Cliff's delta ranking; investigate disagreements as
   interactions rather than hiding them, and state the anonymisation limit in the model card.

## 10. What this file must never contain

- Row counts, fraud rates, correlations or p-values that were not printed by a real run on
  `data/raw/creditcard.csv`.
- Any table or figure presented as real data that came from a synthetic fixture, a blog post or
  another notebook.
- A business meaning attached to `V1`–`V28`.
- Credentials, the dataset file itself, or derived tables committed to Git.

See also: `docs/reports/data_quality_report.md` (validation evidence), `docs/figures/` (the eight
figures the notebooks wrote), `docs/ARCHITECTURE.md` §4 for component boundaries, and
`tests/integration/test_real_dataset_contract.py` for the automated contract check that runs
against the real file.
