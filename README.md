# UPI fraud detection

My M.Sc. final project explored binary classification on 2,666 transaction records with ten input features. I implemented six classifiers including random forest, SVM and logistic regression, plus a feedforward neural network. The Flask prototype supported single-transaction predictions and CSV previews.

## Reference comparison

This repository includes a separate, AI-assisted reconstruction of two baselines. It omits the UPI number and postal code to reduce reliance on identifiers. It fits scaling on the training split only. The original Flask app, neural network weights and transaction data are excluded.

With Python 3.11+ and an authorized local CSV, run

```sh
python -m pip install -r requirements.txt
python evaluate.py path/to/private.csv
```

Required numeric fields are `trans_hour, trans_day, trans_month, trans_year, category, age, trans_amount, state, fraud_risk`. The last field is the binary label (1 for positive). Keep transaction data outside the repository.

The script prints precision, recall and F1 for the positive class on a stratified 15% split. A random split can place the same customer's transactions on both sides. A chronological evaluation and customer-level split would help assess generalization. No production performance is claimed.
