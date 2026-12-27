import io
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from app import EXAMPLE, create_app
from demo_data import synthetic
from evaluate import classical, partition, scores
from features import FEATURES, inputs


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app(lambda x: 0.85, {"training_rows": 50, "epochs": 3}).test_client()

    def test_input_order_and_identifiers(self):
        df = synthetic(20)
        expected = inputs(df)
        df["upi_number"] = 999
        df["zip"] = 456
        np.testing.assert_array_equal(inputs(df[df.columns[::-1]]), expected)
        self.assertEqual(expected.shape, (20, 8))

    def test_date_and_amount_validation(self):
        for change in ({"trans_hour": 24}, {"trans_amount": "nan"}, {"age": -1},
                       {"trans_day": 31, "trans_month": 2}, {"category": 4.5}):
            self.assertEqual(self.client.post("/score", data=EXAMPLE | change).status_code, 400)

    def test_time_order(self):
        train, test = partition(synthetic(), "time")
        self.assertTrue(train.trans_month.max() < test.trans_month.min())
        self.assertFalse(set(train.index) & set(test.index))

    def test_scores(self):
        r = scores("case", [1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual((r["precision"], r["recall"], r["f1"]), (.5, .5, .5))

    def test_saved_results(self):
        for split, n in [("random", 400), ("time", 321)]:
            data = pd.read_csv(Path(__file__).resolve().parents[1] / "results" / (split + ".csv"))
            self.assertEqual(set(data.model), set(classical()) | {"Dense network"})
            for r in data.itertuples():
                self.assertEqual(r.tp + r.fp + r.tn + r.fn, n)
                self.assertAlmostEqual(r.precision, r.tp / (r.tp + r.fp), places=5)
                self.assertAlmostEqual(r.recall, r.tp / (r.tp + r.fn), places=5)
                self.assertAlmostEqual(r.f1, 2*r.tp / (2*r.tp + r.fp + r.fn), places=5)

    def test_form(self):
        response = self.client.post("/score", data=EXAMPLE)
        self.assertIn(b"0.850", response.data)
        self.assertIn("no-store", response.headers["Cache-Control"])

    def test_csv(self):
        def send(df):
            return self.client.post("/preview", data={"file": (io.BytesIO(
                df.to_csv(index=False).encode()), "preview.csv")})
        self.assertEqual(send(synthetic(8)[FEATURES]).data.count(b"<td>"), 40)
        self.assertEqual(send(synthetic(8).assign(upi_number=123)).status_code, 400)
        self.assertEqual(self.client.post("/preview", data=b"x"*530000, content_type="application/x-www-form-urlencoded").status_code, 413)
