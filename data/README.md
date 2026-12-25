# Data card

Source: [Fraud Detection Handbook, simulated-data-raw](https://github.com/Fraud-Detection-Handbook/simulated-data-raw/tree/6e67dbd0a3bfe0d7ec33abc4bce5f37cd4ff0d6a). See the [simulator description](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html) by Le Borgne, Siblini, Lebichot and Bontempi. The pinned data repository has no separate license file. This project distributes its own code and analysis. The 183 daily source files and the derived feature table are excluded. Review upstream terms before redistributing source data. The software license does not grant rights to the source dataset.

Run `python -m fraudpulse.ingest` at the repository root. For offline use place the original GitHub archive for the pinned commit at data/source.zip. The reader checks the revision, total size, file count and SHA-256 of concatenated daily payloads in filename order before unpickling. Never substitute untrusted pickle files or remove the check. Delete an incomplete local archive before retrying.

[Manifest](../reports/manifest.json) · [Daily totals](../reports/daily.csv) · [Feature audit](../reports/features.json)

| Field | Role |
|---|---|
| tx | Unique event identifier and deterministic tie-breaker |
| ts, day | UTC seconds and 1-based day from 1 April 2018 |
| customer, terminal | History keys only |
| amount | Nonnegative synthetic currency units |
| y | Binary outcome available after seven days by design |
| scenario | Simulator mechanism, used only after scoring for diagnostics |

The source has 4,990 observed customers, 10,000 terminals, 14,681 positives, no duplicate transaction IDs and no missing values. Median payment amounts are 44.49 for genuine and 72.22 for fraudulent transactions. The highest genuine amount is 219.98. One simulator rule marks amounts above 220, making the tail unusually easy. Other rules temporarily compromise terminals or alter a customer's spending. Scenario IDs can be overwritten by later rules.

There is no transfer type, balance or settlement rule flag in this dataset. A terminal is a merchant endpoint. Treating it as a PaySim recipient account would give misleading semantics. The project keeps the customer–terminal edge, historical distinct counts and first visit indicator. It uses no source scenario, raw ID, future settlement field or current outcome as a feature.

![Volume and prevalence](../reports/timeline.png)
