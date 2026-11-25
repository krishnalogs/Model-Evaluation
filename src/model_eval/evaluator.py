from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EvaluationResult:
    model_name: str
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {"model_name": self.model_name, **self.metrics}


class ModelEvaluator:
    def classification(
        self,
        model_name: str,
        y_true: Iterable[object],
        y_pred: Iterable[object],
    ) -> EvaluationResult:
        truth = np.asarray(list(y_true))
        predicted = np.asarray(list(y_pred))
        if truth.ndim != 1 or predicted.ndim != 1:
            raise ValueError("Classification targets must be one-dimensional.")
        if truth.shape != predicted.shape:
            raise ValueError("y_true and y_pred must contain the same number of values.")
        if truth.size == 0:
            raise ValueError("Classification targets cannot be empty.")

        labels = np.unique(np.concatenate((truth, predicted)))
        correct = truth == predicted
        accuracy = float(correct.mean())

        per_class = []
        precisions = []
        recalls = []
        f1_scores = []
        matrix = np.zeros((len(labels), len(labels)), dtype=int)
        label_to_index = {label: index for index, label in enumerate(labels)}
        for actual, predicted_label in zip(truth, predicted):
            matrix[label_to_index[actual], label_to_index[predicted_label]] += 1

        for index, label in enumerate(labels):
            true_positive = int(matrix[index, index])
            false_positive = int(matrix[:, index].sum() - true_positive)
            false_negative = int(matrix[index, :].sum() - true_positive)
            precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
            recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
            per_class.append(str(label))

        metrics = {
            "accuracy": accuracy,
            "precision_macro": float(np.mean(precisions)),
            "recall_macro": float(np.mean(recalls)),
            "f1_macro": float(np.mean(f1_scores)),
            "confusion_matrix": matrix,
            "labels": np.asarray(per_class),
        }
        return EvaluationResult(model_name=model_name, metrics=metrics)

    def regression(
        self,
        model_name: str,
        y_true: Iterable[float],
        y_pred: Iterable[float],
    ) -> EvaluationResult:
        truth = np.asarray(list(y_true), dtype=float)
        predicted = np.asarray(list(y_pred), dtype=float)
        if truth.ndim != 1 or predicted.ndim != 1:
            raise ValueError("Regression targets must be one-dimensional.")
        if truth.shape != predicted.shape:
            raise ValueError("y_true and y_pred must contain the same number of values.")
        if truth.size == 0:
            raise ValueError("Regression targets cannot be empty.")

        residual = predicted - truth
        squared_error = residual**2
        absolute_error = np.abs(residual)
        mse = float(squared_error.mean())
        mae = float(absolute_error.mean())
        rmse = float(np.sqrt(mse))
        total_variance = float(((truth - truth.mean()) ** 2).sum())
        residual_sum = float(squared_error.sum())
        r2 = 1.0 - residual_sum / total_variance if total_variance else 0.0

        return EvaluationResult(
            model_name=model_name,
            metrics={"mae": mae, "mse": mse, "rmse": rmse, "r2": r2},
        )


def save_results(results: Iterable[EvaluationResult], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame([
        {key: value for key, value in result.to_dict().items()
         if not isinstance(value, (np.ndarray,))}
        for result in results
    ])
    data.to_csv(path, index=False)
    return path

