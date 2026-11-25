# Model Evaluation

A lightweight Python framework for comparing model predictions and exporting evaluation results.

## Setup

```powershell
cd "model-evaluation"
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Example

```powershell
python examples/evaluate_example.py
```

The example writes `results/example_evaluation.csv` and prints a metrics summary.

