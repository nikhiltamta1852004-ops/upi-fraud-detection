"""Local teaching interface. Only load models you trained yourself."""
import json
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request

from features import FEATURES, LIMITS, TARGET, inputs

EXAMPLE = dict(zip(FEATURES, (14, 16, 5, 2022, 3, 29, 425.50, 7)))
LABELS = ["Hour", "Day", "Month", "Year", "Category code", "Age", "Amount", "State code"]


def create_app(predict, run):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 512 * 1024

    def page(**context):
        return render_template("index.html", keys=FEATURES, limits=LIMITS,
                               labels=LABELS, run=run, **context)

    @app.get("/")
    def index():
        return page(values=EXAMPLE)

    @app.post("/score")
    def score():
        values = {key: request.form.get(key, "") for key in FEATURES}
        try:
            x = inputs(pd.DataFrame([values]))
        except ValueError as error:
            return page(values=values, error=str(error)), 400
        return page(values=values, score=float(predict(x)))

    @app.post("/preview")
    def preview():
        upload = request.files.get("file")
        if not upload or not upload.filename.lower().endswith(".csv"):
            return page(values=EXAMPLE, error="Choose a CSV file."), 400
        try:
            sample = pd.read_csv(upload.stream, nrows=5, index_col=False, compression=None)
            if set(sample) not in (set(FEATURES), set(FEATURES + [TARGET])):
                raise ValueError
            inputs(sample)
        except (ValueError, UnicodeError, pd.errors.ParserError):
            return page(values=EXAMPLE, error="Use the demo CSV format with numeric fields only."), 400
        return page(values=EXAMPLE, rows=sample[FEATURES].values.tolist())

    @app.errorhandler(413)
    def too_large(_):
        return page(values=EXAMPLE, error="Upload a file smaller than 512 KB."), 413

    @app.after_request
    def headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'; form-action 'self'"
        return response
    return app


def load_app(folder=Path("artifacts")):
    from tensorflow import keras
    run = json.loads((folder / "run.json").read_text())
    if run["features"] != FEATURES:
        raise ValueError("Model schema differs from the app. Train again.")
    net = keras.models.load_model(folder / "network.keras", compile=False, safe_mode=True)
    return create_app(lambda x: net(x, training=False).numpy()[0, 0], run)


if __name__ == "__main__":
    load_app().run(host="127.0.0.1", port=5000, debug=False)
