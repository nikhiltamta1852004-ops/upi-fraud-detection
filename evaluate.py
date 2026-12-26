"""Run a reference comparison on a local CSV. Prints aggregate scores only."""
import sys
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def evaluate(path):
    data = pd.read_csv(path)
    features = 'trans_hour trans_day trans_month trans_year category age trans_amount state'.split()
    x, y = data[features], data['fraud_risk']
    if set(y.unique()) != {0, 1}:
        raise ValueError('Expected both 0 and 1 in fraud_risk')
    train, test, target, actual = train_test_split(x, y, test_size=0.15, stratify=y, random_state=42)
    models = {
        'Logistic regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        'Random forest': RandomForestClassifier(n_estimators=150, random_state=42)
    }
    for name, model in models.items():
        pred = model.fit(train, target).predict(test)
        print(name, *(f'{metric(actual, pred, zero_division=0):.3f}' for metric in
                      [precision_score, recall_score, f1_score]))

if __name__ == '__main__':
    evaluate(sys.argv[1])
