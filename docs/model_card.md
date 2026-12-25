# Model card · fp-8c52d921c7

**Intended use.** Rank a simulated review queue or suggest manual inspection. No automatic declines. The model was trained on synthetic, single-currency, second-resolution payment events. There is no basis for a real deployment decision or a fairness claim.

**Release.** CatBoost 1.2.8, 180 trees, depth 6, learning rate 0.09, seed 42, unweighted Logloss. The selected family and frozen threshold live in [model.json](../artifacts/model.json). The service verifies the binary digest, feature version and ordered names before accepting requests. A score measures modeled risk on this distribution. Probability estimates on other traffic require fresh calibration.

| Input family | Definition at event time t |
|---|---|
| amount, hour, weekday | Current amount, UTC hour and Monday-based weekday |
| n1h, n24, sum24 | Customer counts over one hour and one day, plus daily spend |
| n14d, mean14, sd14, since | Prior 14-day count, mean, population standard deviation and seconds since last purchase |
| ratio, z_amount, velocity | Amount / (1 + mean), centered amount / (1 + SD), hourly count / (1 + daily count) |
| visits24, sales24, visits14 | Terminal daily volume and turnover, 14-day volume |
| known, bad, bad_rate | Terminal labels from [t−14d, t−7d], positives and positives / (known + 2) |
| pair14, new_pair, pair_since | Purchases at this terminal by this customer in prior 14 days, unseen pair indicator and elapsed seconds |
| reach24, diversity24 | Distinct customers at the terminal and distinct terminals of the customer in one day |

The production of training features assumes a seven-day label delay. The demo also records a receipt timestamp for imported labels. A late outcome enters the terminal history at its actual receipt time and expires 14 days after the payment.

All unlabeled windows include the lower bound and exclude t. Empty counts, totals, means and deviations default to zero. Missing elapsed times are −1. A cold client has little context. Of 138 holdout payments without 14-day history, none had a positive label. Cold-start recall is therefore undefined.

**Test.** AP 0.6541, day bootstrap interval [0.6274, 0.6827], ROC AUC 0.9029, Brier 0.00430, log loss 0.02114. Check [test.json](../reports/test.json) for the unrounded policy, sensitivity and economic scenarios. No protected demographic attributes are available.

**Dependencies.** If the transaction clock, currency unit or label delay changes, replay the feature logic and reconsider the decision threshold. A new customer population, a new merchant mix or adaptive fraud may invalidate historical precision.
