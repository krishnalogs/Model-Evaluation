# LLM Model Evaluation

Compare hosted and local language models against a CSV dataset. The runner makes asynchronous API calls with bounded concurrency, retries transient failures, caches successful generations in SQLite, and exports aggregate and per-example results with an HTML report.

## Requirements and setup

Python 3.12 or newer:

```powershell
cd "model-evaluation"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
Copy-Item .env.example .env
```

Add your provider keys to `.env`. Never commit `.env`; it is ignored by git.
The configured models run independently, so a missing key or unavailable model is
reported as an error for that model rather than stopping the rest of the benchmark.

## Configure and run

Edit `config.yaml` to select task, sample size, random seed, concurrency, retries,
dataset, metrics, and models. Update model IDs and token prices to match the
provider's current catalog and your account; prices in the sample configuration
are starting estimates, not live pricing. The Claude entries are configured for
the requested 5.5 model IDs; if those IDs are not enabled in your account, replace
them with IDs listed by Anthropic. Supported providers:

| Provider | API key variable | Notes |
| --- | --- | --- |
| `anthropic` | `ANTHROPIC_API_KEY` | Native Messages API |
| `openai` | `OPENAI_API_KEY` | OpenAI Chat Completions API |
| `gemini` | `GOOGLE_API_KEY` | Gemini `generateContent` API |
| `ollama` | none | Local OpenAI-compatible Ollama endpoint |

```powershell
python -m model_eval --config config.yaml
python -m model_eval --input path\to\my_dataset.csv --sample-size 25 --output-dir results\trial
```

CSV files must contain `prompt` and `reference_answer` columns. An optional `id`
column is used in error analysis; otherwise, the sampled row number is used.
The included `examples/qa.csv` is a small question-answering smoke-test dataset.
Available metrics are `exact_match` (case/punctuation/whitespace normalized),
`accuracy` (an alias for exact match), and `rouge_l`. Responses are sent to the
configured model providers; do not use sensitive prompts unless permitted by
those providers. Cached prompts and responses are stored locally in `.cache`.

The local model example uses Ollama. Install Ollama, download the configured
model (`ollama pull qwen2.5:7b`), and start its local server before running.

## Outputs

The configured output directory (default `results/`) contains:

- `comparison.csv`: one row per model with metric scores, success rate, average
  uncached latency, token usage, pricing-based cost estimate, and usage completeness.
- `per_example.csv`: prompts, references, responses, metrics, latency, token usage,
  cache status, and explicit error details for each model/example pair.
- `metrics.png`: metric comparison bar chart.
- `report.html`: compact comparison report with chart and generation errors.

Cost estimates use the per-million-token values in `config.yaml`; local Ollama
cost is zero by default. Cached requests report zero latency and are excluded
from mean API latency. If provider usage data is missing, the report marks
`usage_complete` as false and leaves that example's cost blank.

## Tests and legacy metric helpers

```powershell
python -m unittest discover -s tests -v
```

The original `ModelEvaluator` classification and regression helpers remain
available. For example:

```powershell
python -m model_eval --type classification --true cat dog --pred cat cat
```
