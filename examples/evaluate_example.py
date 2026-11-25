from model_eval import ModelEvaluator
from model_eval.evaluator import save_results


def main() -> None:
    evaluator = ModelEvaluator()

    classification = evaluator.classification(
        "baseline_classifier",
        [0, 1, 1, 2, 2, 0, 1, 2],
        [0, 1, 2, 2, 1, 0, 1, 2],
    )
    regression = evaluator.regression(
        "baseline_regressor",
        [12.0, 14.5, 17.0, 19.5, 22.0],
        [11.5, 15.0, 16.5, 20.0, 21.0],
    )

    print(classification)
    print(regression)
    output = save_results([classification, regression], "results/example_evaluation.csv")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()

