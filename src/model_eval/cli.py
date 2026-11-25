import argparse
import json

from .evaluator import ModelEvaluator


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate model predictions.")
    parser.add_argument("--type", choices=("classification", "regression"), required=True)
    parser.add_argument("--name", default="model")
    parser.add_argument("--true", dest="y_true", nargs="+", required=True)
    parser.add_argument("--pred", dest="y_pred", nargs="+", required=True)
    args = parser.parse_args()

    evaluator = ModelEvaluator()
    if args.type == "classification":
        result = evaluator.classification(args.name, args.y_true, args.y_pred)
    else:
        result = evaluator.regression(
            args.name,
            [float(value) for value in args.y_true],
            [float(value) for value in args.y_pred],
        )
    print(json.dumps(result.to_dict(), indent=2, default=lambda value: value.tolist()))


if __name__ == "__main__":
    main()

