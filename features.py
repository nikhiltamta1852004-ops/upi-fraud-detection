"""Input contract shared by the trainer and the local demo."""
from datetime import date
import numpy as np
import pandas as pd

LIMITS = {
    "trans_hour": (0, 23), "trans_day": (1, 31), "trans_month": (1, 12),
    "trans_year": (2000, 2100), "category": (0, 13), "age": (0, 120),
    "trans_amount": (0, 10_000_000), "state": (0, 50),
}
FEATURES = list(LIMITS)
TARGET = "fraud_risk"


def inputs(frame):
    if frame.empty or not set(FEATURES).issubset(frame):
        raise ValueError("Provide a non-empty table with all eight input fields.")
    values = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
    for field, (lo, hi) in LIMITS.items():
        v = values[field]
        if not v.between(lo, hi).all() or (field != "trans_amount" and (v % 1 != 0).any()):
            raise ValueError(f"Check {field}. Expected values from {lo} to {hi}.")
    try:
        for y, m, d in values[["trans_year", "trans_month", "trans_day"]].itertuples(index=False, name=None):
            date(int(y), int(m), int(d))
    except ValueError as exc:
        raise ValueError("Invalid calendar date.") from exc
    return values.to_numpy(dtype=np.float32)


def read_training(path):
    df = pd.read_csv(path, usecols=FEATURES + [TARGET])
    inputs(df)
    if set(df[TARGET]) != {0, 1}:
        raise ValueError("Expected binary fraud_risk labels with both classes present.")
    return df
