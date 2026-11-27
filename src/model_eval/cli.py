from __future__ import annotations

import argparse
import json
import logging

from .benchmark import evaluate
from .config import load_config
from .evaluator import ModelEvaluator


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and compare LLMs on a CSV dataset.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML configuration.")
    parser.add_argument("--input", help="Override the configured CSV dataset path.")
    parser.add_argument("--sample-size", type=int, help="Override the configured sample size.")
    parser.add_argument("--output-dir", help="Override the configured results directory.")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    parser.add_argument("--type", choices=("classification", "regression"), help=argparse.SUPPRESS)
    parser.add_argument("--name", default="model", help=argparse.SUPPRESS)
    parser.add_argument("--true", dest="y_true", nargs="+", help=argparse.SUPPRESS)
    parser.add_argument("--pred", dest="y_pred", nargs="+", help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.type:
        if not args.y_true or not args.y_pred:
            parser.error("--type requires both --true and --pred.")
        evaluator = ModelEvaluator()
        if args.type == "classification":
            result = evaluator.classification(args.name, args.y_true, args.y_pred)
        else:
            result = evaluator.regression(
                args.name, [float(value) for value in args.y_true],
                [float(value) for value in args.y_pred],
            )
        print(json.dumps(result.to_dict(), indent=2, default=lambda value: value.tolist()))
        return

    config = load_config(args.config)
    if args.sample_size is not None or args.output_dir:
        from dataclasses import replace
        from pathlib import Path

        config = replace(
            config,
            sample_size=args.sample_size if args.sample_size is not None else config.sample_size,
            output_dir=Path(args.output_dir).resolve() if args.output_dir else config.output_dir,
        )
    comparison, _ = evaluate(config, args.input)
    print(comparison.to_string(index=False))
    print(f"\nReport saved to: {config.output_dir / 'report.html'}")


if __name__ == "__main__":
    main()
