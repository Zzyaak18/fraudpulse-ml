# FraudPulse

A fraud desk has 100 review slots each day. Would another 50 slots catch more fraud than a better ranking model?

With logistic regression and 100 places a day, the desk caught 1,083 cases in three weeks. Here is what changed when two different policies were replayed on those same dates.

| Change | Extra cases | Extra reviews |
|---|---:|---:|
| Keep logistic regression and raise capacity to 150 | +60 | +1,050 |
| Switch to CatBoost and keep capacity at 100 | **+108** | **0** |

One case means one customer with a fraudulent payment on a given day. The same person can count again tomorrow. [Results at five queue sizes](reports/queue_audit.json)

[Разбор на русском](docs/ru.md) · [Watch the replay](docs/demo.mp4) · [Daily counts](reports/queue_overlap.csv) · [How to reproduce](docs/operations.md)

![Daily customer queue with 100 places and the return on the next 50 reviews](docs/dashboard.png)

## Where the 108 came from

Both models chose the same customer on 1,701 of the 2,100 available slots. Among these shared choices, 1,074 were positive. Each model had 399 choices the other one didn't make. CatBoost picked up 117 cases there, logistic regression picked up nine.

| Ranking | Payment AP | Customer hits | Precision at 100/day | Recall at 100/day |
|---|---:|---:|---:|---:|
| Largest payment first | 0.233 | 370 | 17.6% | 23.2% |
| Logistic regression | 0.539 | 1,083 | 51.6% | 68.0% |
| CatBoost | 0.654 | 1,191 | 56.7% | 74.8% |

All rows use the same 201,450 payments from 10–30 September 2018. AP ranks individual payments. For the queue, a customer's highest score decides their position and any fraudulent payment that day makes the review a hit. No customer appears twice on a single list.

## The assumption that matters most

Payment **1586085** was for 78.06. The customer's recent average was 76.50. All three available outcomes at the terminal were clean. CatBoost gave it a score of 0.00175 and let it through. The terminal had already been compromised.

This failure is common in the simulator. The scorer caught only 2 of 332 compromised-terminal payments before the first positive confirmation in its history window. When confirmations took ten days instead of seven, the daily queue lost 100 hits. Increasing the history window to compensate lost another 19. [How the delay experiment works](docs/feedback.md) · [Other mistakes](docs/error_analysis.md)

## Try it

**No setup.** Download the repository, open [web/index.html](web/index.html) locally and change the daily limit. The fifth tab replays the delay experiment. The last tab needs the local API.

**Local scoring.** Run from the project root using Python 3.12. The trained model is included. On Windows, [start-windows.cmd](start-windows.cmd) handles setup with the Python launcher. On Linux run the following. On macOS use the direct requirements file if a pinned Linux wheel is unavailable.

~~~bash
python -m venv .venv
source .venv/bin/activate
make setup
make serve
~~~

Open [the dashboard](http://127.0.0.1:8000/) or [Swagger](http://127.0.0.1:8000/docs). The demo starts with an empty SQLite history. To use PostgreSQL, copy .env.example to .env, choose a local alphanumeric password and run `docker compose up --build`.

The API scores a payment before the daily list exists. It suggests review at a fixed threshold of about 0.087435. In the holdout this meant **95–148 reviews per day**. Anyone staffing the desk should know that this rule can exceed the daily limit. [Threshold selection and costs](docs/experiment_report.md)

## Follow one prediction through the code

1. [SQL windows](sql/offline_features.sql) exclude transactions at the same second. Confirmations are visible only after seven days.
2. [Training](fraudpulse/train.py) compares eight runs. Selection uses validation AP. Calibration and the final test have separate dates.
3. [Serving](fraudpulse/online.py) reads two indexed histories, scores the payment and stores the result in one transaction. Duplicate deliveries return the original decision.
4. [Parity check](fraudpulse/parity.py) replays 1,000 payments against seeded PostgreSQL history. [All 1,000 scores matched](reports/parity.json).
5. [Queue audit](fraudpulse/queue_audit.py) pairs the models' choices by date and customer, then repeats the ranking with delayed feedback.

For a fresh experiment run `make all` in a separate checkout. It downloads the pinned snapshot and replaces the local model and generated reports. Run `make lint test` for the fast checks. [Setup and troubleshooting](docs/operations.md) · [Model inputs](docs/model_card.md) · [Exploration](notebooks/01_eda.ipynb)

The [Fraud Detection Handbook dataset](data/README.md) contains 1.75 million synthetic payments. One fraud rule uses a hard amount cutoff. The simulator makes some fraud unusually predictable and does not model the effect of an analyst's intervention. The figures above describe that simulation.

Илья Северин
