"""Compare seven classifiers and export a self-contained Keras model."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from features import FEATURES, TARGET, inputs, read_training

SEED = 0


def partition(df, mode):
    if mode == "random":
        return train_test_split(df, test_size=0.15, random_state=SEED)
    if mode != "time":
        raise ValueError("Unknown split")
    month = df.trans_year * 100 + df.trans_month
    return df.loc[month < 202209], df.loc[month >= 202209]


def classical():
    return {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "5-nearest neighbors": KNeighborsClassifier(n_neighbors=5),
        "Linear SVM": SVC(kernel="linear"),
        "Gaussian naive Bayes": GaussianNB(),
        "Decision tree": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
    }


def neural_net(x, y, scaler, epochs):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    layers = tf.keras.layers
    network = tf.keras.Sequential([
        layers.Input(shape=(len(FEATURES),)),
        layers.Normalization(mean=scaler.mean_, variance=scaler.scale_ ** 2),
        layers.Dense(64, activation="relu"),
        layers.Dense(128, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    network.compile(optimizer="adam", loss="binary_crossentropy")
    order = np.random.default_rng(SEED)
    for _ in range(epochs):
        permutation = order.permutation(len(x))
        for start in range(0, len(x), 32):
            ids = permutation[start:start + 32]
            network.train_on_batch(x[ids], y[ids, None])
    return network


def scores(name, actual, predicted):
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return dict(model=name, precision=precision_score(actual, predicted, zero_division=0),
                recall=recall_score(actual, predicted, zero_division=0),
                f1=f1_score(actual, predicted, zero_division=0), tp=tp, fp=fp, tn=tn, fn=fn)


def run(path, mode, out, epochs):
    train, test = partition(read_training(path), mode)
    if epochs < 1 or any(set(d[TARGET]) != {0, 1} for d in (train, test)):
        raise ValueError("Use positive epochs and a split with both classes on each side.")
    x, xt = inputs(train), inputs(test)
    y, yt = (d[TARGET].to_numpy(dtype=np.int32) for d in (train, test))
    scale = StandardScaler().fit(x)
    a, b = scale.transform(x), scale.transform(xt)
    records = [scores(k, yt, model.fit(a, y).predict(b)) for k, model in classical().items()]
    net = neural_net(x, y, scale, epochs)
    records.append(scores("Dense network", yt, net(xt, training=False).numpy().ravel() > 0.5))
    result = pd.DataFrame(records)
    out.mkdir(exist_ok=True, parents=True)
    net.save(out / "network.keras")
    result.to_csv(out / "scores.csv", index=False, float_format="%.6f")
    config = dict(features=FEATURES, split=mode, seed=SEED, epochs=epochs,
                  training_rows=len(train), test_rows=len(test), test_positives=int(yt.sum()))
    (out / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    print(config)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--split", choices=["random", "time"], default="random")
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()
    run(args.csv, args.split, args.out, args.epochs)
