# LLM Model Evaluation

This project runs the same set of prompts through several language models and puts the results side by side. It records each answer, scores it against a reference answer, and reports latency, token usage, and an estimated API cost.
Models can be hosted APIs or a local Ollama model.

## Why use it?

Choosing a model from demos alone can be misleading: models may differ in answer
quality, response time, and cost on the work you actually care about. This tool
gives you a repeatable way to compare them on one dataset, with one set of
settings. Use it to narrow down model choices, spot examples where a model
struggles, and understand the likely cost before scaling up a run.

It is a benchmarking starter project, not a complete benchmark suite. It does
not download MMLU, GSM8K, HumanEval, or other published datasets for you.

## What it does today

- Reads prompts and reference answers from a CSV file.
- Calls Anthropic, OpenAI, Gemini, or an OpenAI-compatible Ollama endpoint.
- Runs requests asynchronously, retries temporary failures, and caches
  successful responses locally in SQLite.
- Scores answers with normalized exact match or ROUGE-L.
- Writes a comparison CSV, a per-example CSV, a chart, and an HTML report.

The current scoring flow is suited to question-and-answer examples. Changing
`task` or the system prompt in `config.yaml` does not add specialized evaluation
for summarization, code generation, reasoning, or classification.

## Requirements and setup

Use Python 3.12 or newer. From the project directory, create and activate a virtual environment, then install the project:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
Copy-Item .env.example .env
```

Put only the API keys you need in `.env`:

| Provider | Environment variable |
| --- | --- |
| Anthropic | `ANTHROPIC_API_KEY` |
| OpenAI | `OPENAI_API_KEY` |
| Gemini | `GOOGLE_API_KEY` |
| Ollama | No key by default |

`.env` is ignored by git. Keep API keys out of config files and source control.
For local evaluation, install Ollama, pull the model you want, and make sure its
server is running. For example:

```powershell
ollama pull qwen2.5:7b
```

## Configure and run

Edit `config.yaml` to choose models, dataset, sample size, random seed,
concurrency, retries, metrics, and token prices. Model IDs and prices in the
sample config are examples; check them against the provider account before a
real run. Change the Ollama model entry if you pulled a different model.

The CSV needs `prompt` and `reference_answer` columns. An optional `id` column
is included in per-example results; without it, the sampled row number is used.
`examples/qa.csv` is a small sample dataset.

```powershell
python -m model_eval --config config.yaml
python -m model_eval --input path\to\my_dataset.csv --sample-size 25 --output-dir results\trial
```

The configured models are attempted independently. If a key is missing or a
model is unavailable, that model's examples are recorded as errors and the
remaining models continue.

## Results

By default, output files are written to `results/`:

- `comparison.csv` summarizes scores, success rate, average uncached latency, token totals, and estimated cost for each model.
- `per_example.csv` contains prompts, expected and generated answers, scores, timing, token counts, cache status, and errors.
- `metrics.png` compares the configured quality metrics.
- `report.html` displays the summary, chart, and generation errors.

Cost estimates use the per-million-token prices in `config.yaml`. Local Ollama
cost is zero by default. Cached responses show zero latency and are excluded
from the average API latency. If a provider does not return token usage, the
cost estimate for that response is left blank.

## Current status and next steps

The test suite has 7 tests and passes on Python 3.12.10. A one-example live
smoke test also completed with the locally installed Qwen 2.5 3B model and
produced all four output files.
The hosted providers have not been tested with real API keys.

Before using this for a full comparison:

1. Add the provider keys you plan to use and confirm the model IDs and prices in
   `config.yaml`.
2. The config currently names Qwen 2.5 7B, while the smoke test used Qwen 2.5
   3B. Pull the configured model or update the config to match your local model.
3. Pick the dataset and sample size for your use case. The included CSV is only
   a small QA example.
4. Run a small sample first, review the responses and costs, then increase the
   sample size if the results look right.

## Possible extensions

These are not needed for the current CSV workflow; each requires code changes
as well as any listed package:

| Extension | What it would add |
| --- | --- |
| Hugging Face `datasets` | Load published datasets instead of preparing CSV files by hand. |
| `bert-score` and PyTorch | Semantic similarity scoring; model weights add disk and setup requirements. |
| LLM-as-judge | Rubric-based evaluation for answers where exact match and ROUGE-L are not enough. This needs a judge prompt, scoring/parsing logic, and may incur API cost. |
| Task-specific scoring | Classification metrics or code-execution checks; each task needs a clear way to score model output. |

## Tests

Run the unit tests with:

```powershell
python -m unittest discover -s tests -v
```

The package also retains its original classification and regression helpers in
`ModelEvaluator`. The CLI's `--type` option provides a simple way to use them:

```powershell
python -m model_eval --type classification --true cat dog --pred cat cat
```
