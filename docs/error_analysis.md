# When the terminal signal arrives late

The fixed payment cutoff misses 439 frauds. Of those, 371 belong to the simulator's compromised-terminal mechanism. The remaining 68 come from the altered-spending mechanism. The deterministic amount scenario contributed no misses.

The clearest failure appears when separating the 1,155 compromised-terminal payments by the history **available at authorization**.

| Mature positives at this terminal | Payments | Found | Missed | Recall |
|---|---:|---:|---:|---:|
| None | 332 | 2 | 330 | 0.60% |
| At least one | 823 | 782 | 41 | 95.02% |

Meanwhile, 726 of 1,051 false alarms had at least one confirmed fraud in the same window. The delayed signal can persist after the simulator returns to ordinary traffic. This is a plausible explanation for part of the observed errors. A positive history alone cannot prove the precise cause of each false alarm.

[Recompute both cohorts](../notebooks/02_error_analysis.ipynb) · [Day, amount decile, activity, cold start and edge slices](../reports/segments.csv)

## Case review

The [interactive report](../web/index.html) contains twelve false positives, twelve false negatives and six controls, spread over score ranks within each group. The following notes group the 24 errors by the evidence that was available to the scorer. They are illustrative and deliberately include extremes.

| Payment IDs | Reading the false positives |
|---|---|
| 1710839, 1636817, 1611291, 1574762 | Every mature payment at the respective terminal was labeled fraud. Even the 50.32 purchase against a 47.8 mean was escalated. |
| 1682436, 1554745 | Seven mature positives each. In the latter case the amount is below the customer mean, yet terminal risk outweighs that evidence. |
| 1616506, 1753294, 1565262 | Two confirmations amid mixed history. For 1616506 the spread of previous amounts matters even more than the terminal rate. |
| 1575072, 1602738 | No confirmed positive. Both amounts exceed twice the historical mean. In 1575072 the ratio adds about 6.2 logits while the standardized deviation partially offsets it. |
| 1738739 | One confirmation out of only two. At score .08745, the decision barely clears the operating point. |

| Payment IDs | Reading the false negatives |
|---|---|
| 1700405, 1564447 | Altered spending. The first score of .08537 narrowly misses review. The second payment is elevated against a low baseline but its standardized deviation offsets the raw ratio. |
| 1665404 | One historical positive out of four. The signal raises risk, yet a 75.01 payment looks typical against an 81.7 mean. |
| 1603365, 1653303, 1706519 | Amounts moderately above prior means. No mature terminal positives. Size alone provides weak evidence. |
| 1697041, 1606955, 1603939 | Small amounts below prior means. All three are actual simulator frauds, illustrating why an amount floor would miss real positives in this replay. |
| 1586085, 1630246, 1722929 | Terminal misuse looks like regular activity. For 1586085 the amount is 78.06 versus a 76.5 mean with three mature genuine payments. |

For a useful control, inspect 1579426. A purchase of just 5.85 was caught after 13 of 13 confirmed frauds. By contrast, 1707557 reached a near-unit score on a 738.25 purchase with zero mature positives.

![Global attribution](../reports/explanation.png)

CatBoost SHAP values explain the additive raw margin before the sigmoid. The base value and all 24 terms are stored for every reviewed case. Global mean absolute contributions use 6,000 sampled payments. One-column permutation measures the AP change on the holdout. Shuffling correlated inputs can create impossible combinations and overstate impact. Neither method establishes causality.

## What happened when confirmations arrived later?

At 10 days, the fixed-lookback queue lost 100 positive customer-days. Extending the lookback lost another 19. [The full sweep](feedback.md) separates the effect of stale history from the number of available observations.

## Next experiment

Freeze this test. On a new chronological window, compare a feed of early analyst confirmations with the seven-day baseline. Log the actual availability time of each confirmation, measure recall before the first mature label and track alarms after the last confirmed incident. Evaluate at the same review budget. Early feedback may be selection-biased because analysts inspect high scores first.
