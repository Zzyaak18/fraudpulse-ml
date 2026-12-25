# What if fraud confirmations arrive late?

The original model expects a seven-day wait. A delay affects two things at once. The latest confirmation is older and fewer outcomes fit inside a 14-day lookback. The second effect can be tested by moving the start of the window.

For example, consider a payment at noon on 20 September.

| Policy | First eligible payment | Latest eligible payment |
|---|---|---|
| Usual seven-day lag | 6 Sep, noon | 13 Sep, noon |
| Ten-day lag, same lookback | 6 Sep, noon | 10 Sep, noon |
| Ten-day lag, restore the seven-day span | 3 Sep, noon | 10 Sep, noon |

All times are UTC. Both endpoints are included. Only three terminal features change — the number of known outcomes, the number of frauds and their smoothed ratio. Customer spending, transaction timestamps, model parameters and daily review slots are frozen. The ordinary seven-day run must reproduce every saved-model score before the script evaluates any other delays.

## Results at 100 customer reviews a day

| Wait | CatBoost, 14-day lookback | CatBoost, seven days of outcomes | Logistic, 14-day lookback | Logistic, seven days of outcomes |
|---:|---:|---:|---:|---:|
| 7 days | 1,191 | 1,191 | 1,083 | 1,083 |
| 8 days | 1,157 | 1,151 | 1,063 | 1,044 |
| 10 days | 1,091 | 1,072 | 997 | 957 |
| 12 days | 972 | 971 | 870 | 868 |
| 14 days | 476 | 881 | 435 | 782 |

At ten days the additional history costs 19 hits for CatBoost and 40 for logistic regression. A longer lookback can bring back evidence from a terminal whose fraud episode has ended. The table cannot distinguish that explanation from a change in the input distribution.

The last row is a boundary test. With a 14-day wait and 14-day lookback, only payments exactly 14 days earlier to the second qualify. There are zero payments with a prior positive signal in that run. Older labels become useful again when practically all current evidence is missing. This row would be a poor estimate for a normal processing delay.

This is a post-hoc stress test on the existing holdout. It did not determine the champion or cutoff. The next experiment needs fresh dates and the actual distribution of reporting delays. It should also account for the fact that analyst decisions determine which outcomes arrive early.

## Check the arithmetic

[Queue changes by day](../reports/queue_overlap.csv) · [Raw outputs](../reports/queue_audit.json) · [Runnable notebook](../notebooks/03_queue.ipynb)

In the ordinary run, the paired daily lead averaged 5.14 cases. Across 10,000 resamples of the 21 daily differences, the 2.5th and 97.5th percentiles were 4.00 and 6.38 cases per day. Resampling paired dates preserves shared daily conditions. Consecutive days can still depend on the same fraud episode, so this interval is descriptive.

After `make data features`, run `python -m fraudpulse.queue_audit` to repeat the comparison with the bundled models. The source of truth for the service is the time a confirmation first arrived. Seeded events use the fixed seven-day assumption. The stress test overrides that assumption only in an offline copy.
