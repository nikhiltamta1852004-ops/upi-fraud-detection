# UPI fraud detection

How well do seven classifiers identify transactions labelled as fraudulent when the test data comes from later months?

**Source and credit** — This is an AI-assisted reimplementation of [anuragaryanyt/upiFraudDetection](https://github.com/anuragaryanyt/upiFraudDetection/tree/971bab004592816842e879d36d8d1a6f530a97fe). The task, data schema, model choices and dense network architecture come from that project. This version adds a chronological evaluation, removes two identifying fields and packages training-time normalization with the Flask model. No licence was visible in the upstream snapshot. This repository excludes its source files, web assets, weights and transaction records.

[Experiment notebook](experiment.ipynb) · [Random split](results/random.csv) · [Later months](results/time.csv) · [Run the demo](#run-the-demo)

## Results

The **random forest** had the highest F1 on the random split. On the later months, the **decision tree** caught 195 of 203 positive cases and raised three false alarms. The dense network missed 19 positive cases and raised eight false alarms on the same rows.

| Model | Random F1 | Later F1 | Later precision | Later recall |
|---|---:|---:|---:|---:|
| Random forest | **96.94%** | 96.26% | 97.47% | 95.07% |
| Decision tree | 95.48% | **97.26%** | 98.48% | 96.06% |
| Dense network | 88.70% | 93.16% | 95.83% | 90.64% |
| 5-nearest neighbors | 85.22% | 86.00% | 85.78% | 86.21% |
| Linear SVM | 81.50% | 86.26% | 97.52% | 77.34% |
| Logistic regression | 81.07% | 86.03% | 96.91% | 77.34% |
| Gaussian naive Bayes | 80.71% | 86.08% | 90.27% | 82.27% |

These scores come from new runs on the upstream CSV. Each split uses all 2,666 rows. The positive class is `fraud_risk = 1`.

- **Random** — 2,266 training rows and 400 test rows, including 230 positives. The test fraction is 15% with seed 0.
- **Later months** — 2,345 training rows through August 2022 and 321 test rows from September through December 2022, including 203 positives.

The dataset has 1,578 positive labels (59.2%). Its collection method and label quality are unverified. Both splits may include repeat customers, and numeric category and state codes may introduce artificial ordering. The test sets differ in size and class balance. These results cannot establish performance on live UPI payments.

## Run the demo

Use Python 3.12 in a virtual environment. Run these commands from the repository root. The example uses a new synthetic dataset with artificial labels based on transaction amount, hour and random noise.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo_data.py
python evaluate.py demo.csv --epochs 5
python app.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Skip the data generation step if `demo.csv` already exists.

Open [the local app](http://127.0.0.1:5000). Change the example amount and hour, then calculate the score. You can also preview the first five rows of `demo.csv`. Use fictional values only. The app demonstrates the dense network with a threshold of 0.50. Its score is uncalibrated.

![Local Flask demo scoring a fictional transaction after five training epochs](docs/demo.png)

## Reproduce the comparison

If you have authorized access to the original `dataset/upi_fraud_dataset.csv`, point the commands below at your local copy. Synthetic data will produce different scores.

```bash
python evaluate.py dataset/upi_fraud_dataset.csv --split random --out artifacts-random
python evaluate.py dataset/upi_fraud_dataset.csv --split time --out artifacts-time
python -m unittest discover -s tests -v
```

[Training code](evaluate.py) reads eight of the original ten predictors. It excludes the account number and postal code. [Input validation](features.py) checks calendar dates, ranges and feature order.

| Input | Expected values |
|---|---|
| trans_hour, trans_day, trans_month, trans_year | Hour 0–23 and a valid date in 2000–2100 |
| category, state | Integer codes 0–13 and 0–50 respectively |
| age, trans_amount | Age 0–120 and amount 0–10,000,000 |
| fraud_risk | Binary training label, optional for CSV preview |

Each run fits a standard scaler on training rows only. The network embeds the same normalization statistics, so inference requires no training CSV. Two ReLU layers of 64 and 128 units feed one sigmoid output. Training uses Adam, binary cross-entropy, batches of 32 and 200 epochs by default. Exact neural scores may vary across environments.

Each output directory contains `scores.csv`, `run.json` and `network.keras`. The Flask demo loads from `artifacts/` by default. Only load models you trained locally.
