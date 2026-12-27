"""Create practice data with artificial labels for a quick local smoke test."""
import numpy as np
import pandas as pd

def synthetic(n=800):
    rng = np.random.default_rng(15)
    f = pd.DataFrame({
        "trans_hour": rng.integers(0, 24, n), "trans_day": rng.integers(1, 29, n),
        "trans_month": rng.integers(1, 13, n), "trans_year": 2022,
        "category": rng.integers(0, 14, n), "age": rng.integers(18, 85, n),
        "trans_amount": rng.uniform(10, 2500, n).round(2), "state": rng.integers(0, 51, n)
    })
    z = (f.trans_amount - 1600) / 430 + (f.trans_hour < 5) * 1.5
    f["fraud_risk"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return f

if __name__ == "__main__":
    synthetic().to_csv("demo.csv", index=False, mode="x")
