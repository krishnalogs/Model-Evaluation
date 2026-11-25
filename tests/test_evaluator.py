import unittest

from model_eval import ModelEvaluator


class ModelEvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = ModelEvaluator()

    def test_classification_metrics(self) -> None:
        result = self.evaluator.classification(
            "classifier",
            ["cat", "dog", "cat", "dog"],
            ["cat", "cat", "cat", "dog"],
        )
        self.assertAlmostEqual(result.metrics["accuracy"], 0.75)
        self.assertAlmostEqual(result.metrics["precision_macro"], 0.8333333333333333)
        self.assertAlmostEqual(result.metrics["recall_macro"], 0.75)

    def test_regression_metrics(self) -> None:
        result = self.evaluator.regression(
            "regressor",
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
        )
        self.assertEqual(result.metrics["mae"], 0.0)
        self.assertEqual(result.metrics["rmse"], 0.0)
        self.assertEqual(result.metrics["r2"], 1.0)

    def test_mismatched_lengths_raise(self) -> None:
        with self.assertRaises(ValueError):
            self.evaluator.regression("regressor", [1.0, 2.0], [1.0])


if __name__ == "__main__":
    unittest.main()
