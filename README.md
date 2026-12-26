# Customer Behaviour Prediction

Predicts which customers of an online retailer will **churn**, who will **buy in the next 30 days** and what they are likely to **spend in 90 days**, and shows it in an offline interactive dashboard.

![Overview](docs/ov.png)

## Data
[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): real transactions of a UK-based online retailer, Dec 2009 to Dec 2011.
Chen, D. (2012), UCI Machine Learning Repository, https://doi.org/10.24432/C5CG6D, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

`data/retail.zip` is a modified copy: both Excel sheets combined, rows without a customer ID removed, and only Invoice, Quantity, InvoiceDate, Price, Customer ID and Country kept.

`pipeline.py` then:
- removes the 1-9 December 2010 rows that appear in both sheets,
- drops zero and negative prices,
- treats cancellations as returns, and ignores a purchase once a matching cancellation has happened.

## Method
- **Time-based validation.** Features use only data up to a snapshot date. Models are chosen on a validation snapshot and scored once on a newer test snapshot.
- **Models.** Logistic/Ridge regression, Random Forest, Gradient Boosting and XGBoost (small grid search).
- **Segments.** K-Means (k=4) on recency, frequency and spend.
- **Explanations.** For each customer, the features whose typical value would lower churn risk the most.
- **Actions.** Based on churn risk first, then value and segment.

## Results (test snapshot: 10 Sep 2011, 4,305 customers)

| Task | Selected model | Result |
|---|---|---|
| Churn (no order in 90 days) | XGBoost | ROC-AUC 0.771, recall 0.928, precision 0.603 |
| Purchase in 30 days | XGBoost | ROC-AUC 0.770, precision 0.764, recall 0.217 |
| Spend in 90 days | XGBoost | MAE £468, R² 0.534 |

Ranking churn by recency alone gives ROC-AUC 0.707.

### Known weakness: seasonality
The test window (Sep to Dec) is the holiday season. Churn there was **49%**, against 63-70% in the earlier snapshots, so the model **predicts 65% on average and overstates churn risk**. The same effect lowers purchase recall. Use the scores to **rank** customers, not as exact probabilities. Two years of data are not enough to learn a yearly pattern reliably.

## Run
```bash
pip install -r requirements.txt   # Python 3.12 or newer; versions are pinned
python pipeline.py                # trains, writes outputs/ and updates index.html
python run.py                     # opens the dashboard
```
To only view the dashboard, `python run.py` is enough (no packages). Use `python3` on Mac/Linux.
First use: create an account (the first one becomes admin).

## Test
```bash
pip install -r requirements-dev.txt
playwright install chromium
pytest
```

## Screenshots
| Churn | What-if |
|---|---|
| ![Churn](docs/ch.png) | ![What-if](docs/wi.png) |

![Customers](docs/cu.png)

## Limitations
- Login is a browser-only demo and does not protect the data inside `index.html`.
- What-if uses an assumed save rate and inherits the overstated churn scores. It is not a causal estimate.
- Many customers are businesses, so a few very large orders dominate spend.
- Desktop layout that fills the window; very small screens show it scaled down.

## Credits
[Chart.js](https://www.chartjs.org) 4.4.1 (MIT), included as `chart.umd.js`.
