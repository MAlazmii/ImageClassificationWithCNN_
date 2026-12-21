"""Offline checks for the error analysis and the recorded ten-epoch run."""
import json
import unittest
from pathlib import Path

import numpy as np

from train import CLASSES, evaluate


class EvaluationTests(unittest.TestCase):
    def test_repeated_cells_and_matrix_orientation(self):
        result = evaluate([1, 1, 1, 5], np.eye(10)[[2, 2, 1, 5]])
        expected = np.zeros((10, 10), dtype=int)
        expected[1, 2] = 2
        expected[1, 1] = expected[5, 5] = 1
        np.testing.assert_array_equal(result["confusion_true_by_predicted"], expected)
        self.assertEqual(result["test_count"], 4)
        self.assertEqual(result["test_accuracy"], 0.5)

    def test_errors_only_stable_ties_and_limit(self):
        # Index 0 is correct. Indices 1–3 tie across the twelve-error cutoff.
        confidence = np.array([1, .7, .7, .7, .61, .95, .87, .86, .85,
                               .84, .83, .82, .81, .80, .79])
        scores = np.zeros((len(confidence), 10))
        scores[:, 4], scores[:, 6] = confidence, 1 - confidence
        labels = [4] + [6] * (len(scores) - 1)
        errors = evaluate(labels, scores)["most_confident_errors"]
        expected = list(range(5, 15)) + [1, 2]
        self.assertEqual(errors, [
            dict(test_index=i, actual=6, predicted=4, confidence=confidence[i])
            for i in expected
        ])

    def test_perfect_predictions_have_no_errors(self):
        result = evaluate(np.arange(10), np.eye(10))
        self.assertEqual(result["test_accuracy"], 1.0)
        self.assertEqual(result["most_confident_errors"], [])

    def test_invalid_labels(self):
        for labels in ([-1], [10], [1.0], [True], [[1]], []):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                evaluate(labels, np.eye(10)[:len(labels)])

    def test_invalid_probabilities(self):
        for scores in (np.eye(9)[:1], np.eye(10)[:2], np.zeros((1, 10)),
                       [[1.1, -.1] + [0] * 8], [[np.nan] + [0] * 9],
                       [[np.inf] + [0] * 9]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                evaluate([0], scores)


class RecordedRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("ten-epochs.json")
        cls.report = json.loads(path.read_text(encoding="utf-8"))

    def test_configuration_and_raw_data(self):
        r = self.report
        for key, value in dict(mode="Fashion-MNIST", epochs=10, seed=42, device="CPU",
                               train_count=48000, validation_count=12000, test_count=10000,
                               batch_size=128, parameter_count=225418).items():
            self.assertEqual(r[key], value, key)
        self.assertEqual(r["class_names"], CLASSES)
        self.assertEqual(len(set(CLASSES)), 10)
        for library in ("python", "numpy", "tensorflow", "keras", "sklearn"):
            self.assertTrue(r["runtime"][library])
        # Independently derived from the four uncompressed IDX payloads without headers.
        self.assertEqual(r["data_sha256"], {
            "train": "2e487a6c89124f78f2d7521542223cafe96f7123c3ca13d447772ac6ecbb3012",
            "labels": "657fbd221bfc9f4198cc14b5619cc33ec57c58dd0e47af4d99d6650759e869a7",
            "test": "c867c93ff95360594e8ec3287995350b824dd110b11595c0e13d5423f621867a",
            "test_labels": "3d0e6c6ea990b53b6f8f500a41cac93881d981b315f84578b7d915342ade01e9",
        })

    def test_training_and_validation_history(self):
        for metric in ("accuracy", "loss", "val_accuracy", "val_loss"):
            with self.subTest(metric=metric):
                values = np.asarray(self.report["history"][metric])
                self.assertEqual(values.shape, (10,))
                self.assertTrue(np.isfinite(values).all())
                self.assertTrue((values >= 0).all())
                if metric.endswith("accuracy"):
                    self.assertTrue((values <= 1).all())

    def test_class_counts_and_accuracy(self):
        matrix = np.asarray(self.report["confusion_true_by_predicted"])
        self.assertEqual(matrix.shape, (10, 10))
        self.assertIn(matrix.dtype.kind, "iu")
        self.assertTrue((matrix >= 0).all())
        np.testing.assert_array_equal(matrix.sum(axis=1), np.full(10, 1000))
        self.assertEqual(matrix.sum(), self.report["test_count"])
        self.assertEqual(matrix.trace() / matrix.sum(), self.report["test_accuracy"])

    def test_errors_are_ranked_unique_and_supported_by_matrix(self):
        r = self.report
        errors = r["most_confident_errors"]
        self.assertEqual(len(errors), 12)
        self.assertEqual(errors, sorted(errors, key=lambda e: (-e["confidence"], e["test_index"])))
        self.assertEqual(len({e["test_index"] for e in errors}), len(errors))
        remaining = np.array(r["confusion_true_by_predicted"])
        for e in errors:
            self.assertIn(e["test_index"], range(r["test_count"]))
            actual, predicted = e["actual"], e["predicted"]
            self.assertIn(actual, range(10))
            self.assertIn(predicted, range(10))
            self.assertNotEqual(actual, predicted)
            self.assertTrue(.1 <= e["confidence"] <= 1)
            remaining[actual, predicted] -= 1
            self.assertGreaterEqual(remaining[actual, predicted], 0)


if __name__ == "__main__":
    unittest.main()
