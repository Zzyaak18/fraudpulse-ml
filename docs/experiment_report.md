# Which history is worth storing?

A payment above 220 almost gives away one rule of this simulator. A more useful test is whether history helps rank the many ordinary-looking payments. The same 24 features feed the linear reference and the complete tree models.

## Time contract

| Days, inclusive | Purpose |
|---|---|
| 1–14 | Fill trailing windows |
| 15–106 | Fit candidate parameters |
| 114–134 | Early stopping by validation Logloss and selection by AP |
| 142–155 | Probability check and payment threshold |
| 163–183 | Frozen test |

Each unused seven-day interval absorbs label latency. Events in these gaps still contribute history when causally available. Later test payments can use earlier test labels **only after** seven days. This estimates a sequential replay with fixed parameters and changing state. The holdout is excluded from fitting, preprocessing and threshold choice.

Inside training, expanding windows ending on days 48, 68 and 89 preceded assessment on days 56–65, 76–85 and 97–106. The 90-tree diagnostic models scored .6485, .6780 and .6728 AP versus .5638, .5826 and .5636 for logistic regression. Early stopping used the same fold windows, so the numbers are development diagnostics. [Fold details and coefficients](../reports/folds.json)

## Validation

| Trial | AP | Daily customer P@100 |
|---|---:|---:|
| Amount descending | .2231 | .1743 |
| Scaled logistic regression | .5510 | .5019 |
| Trees on amount and clock | .1134 | .1729 |
| Without six terminal features | .3416 | .2405 |
| Without five edge and reach features | .6583 | .5652 |
| Full depth 6 | .6677 | .5710 |
| Full depth 8 | .6667 | .5714 |
| Positive weight 8 | .6518 | .5671 |

The short-list was restricted to the three full models. Depth 8 found one extra customer-day on validation, but depth 6 ranked payments slightly better. Full depth-6 validation AP varied from .6648 to .6678 across three seeds. That spread exceeds the depth comparison. The evidence supports using the smaller model without claiming that depth 6 is generally superior. Class weighting raised ROC AUC to .9061 while hurting AP. The clock-only model ranks many large amounts together, which can underperform raw amount sorting.

The terminal ablation keeps pair and reach features. Its .3261 AP gap measures the combined loss of terminal volume and label signals. The edge block adds only .0094 AP here. Neither isolated pair count nor the new-pair flag was used in a split by this release.

[Eight runs](../reports/experiments.json) · [Seed sensitivity](../reports/seeds.json) · [Linear coefficients](../reports/linear.json)

## Calibration and policy

A logistic transformation was fit to raw margins for days 142–148 and checked retrospectively on 149–155. All those labels had arrived before day 163. The check is internal to calibration. Log loss increased from .021424 to .021468 and Brier from .004286 to .004293. The release keeps raw probabilities. On all calibration negatives the cutoff was placed just above the first score outside a 0.5% false-positive allowance. Ties at that boundary stay out of review.

| Holdout payments | Positive | Genuine |
|---|---:|---:|
| Review | 1,350 | 1,051 |
| Pass | 439 | 198,610 |

At the threshold, daily review volume varied from 95 to 148. Test FPR drifted 0.026 percentage points above budget. The [sensitivity table](../reports/test.json) describes alternative thresholds without selecting a new one. AP is average precision with recall increments. The 95% interval uses 300 whole-day resamples with seed 42. A 21-day sample and serial dependence limit its interpretation.

For customer ranking, both the maximum score and any positive outcome are computed per customer-day. They may refer to different payments. Daily top K uses ascending customer ID for ties. Precision divides pooled hits by slots. Recall divides them by all positive customer-days. A separate payment-only top 100 finds 1,303 out of 1,789 frauds. Its precision is 62.05%.

[The paired comparison](feedback.md) also checks how often each model selects a positive customer-day that the other one missed.

![Payment precision, recall and reliability](../reports/performance.png)

## Scenario economics

At the fixed payment threshold the flagged fraud amount is 201,446.19 synthetic units out of 225,776.56. Modeled benefit equals recovered share × flagged fraud amount − review cost × 2,401 − false alarm friction × 1,051. Assumptions of 60%, 2 and 5 give 110,810.71 units. With 20%, 5 and 10 the result falls to 17,774.24. At 80%, 1 and 1 it reaches 157,704.95. All values are illustrative. No recovery, real customer harm or monetary saving was observed.
