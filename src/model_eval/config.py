from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


@dataclass(frozen=True)
class ModelConfig:
    name: str
    provider: str
    model: str
    api_key_env: str
    base_url: str | None
    input_cost_per_million: float
    output_cost_per_million: float
    max_tokens: int = 1024
    temperature: float = 0.0


@dataclass(frozen=True)
class EvaluationConfig:
    task: str
    dataset: Path
    output_dir: Path
    cache_path: Path
    sample_size: int
    seed: int
    concurrency: int
    retries: int
    retry_backoff_seconds: float
    timeout_seconds: float
    metrics: tuple[str, ...]
    system_prompt: str
    models: tuple[ModelConfig, ...]


def load_config(path: str | Path) -> EvaluationConfig:
    config_path = Path(path).resolve()
    load_dotenv(config_path.parent / ".env")
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    root = config_path.parent
    evaluation = raw.get("evaluation", {})
    paths = raw.get("paths", {})
    model_configs = tuple(
        ModelConfig(
            name=str(item["name"]),
            provider=str(item["provider"]).lower(),
            model=str(item["model"]),
            api_key_env=str(item.get("api_key_env", "")),
            base_url=item.get("base_url"),
            input_cost_per_million=float(item.get("input_cost_per_million", 0)),
            output_cost_per_million=float(item.get("output_cost_per_million", 0)),
            max_tokens=int(item.get("max_tokens", 1024)),
            temperature=float(item.get("temperature", 0)),
        )
        for item in raw.get("models", [])
    )
    if not model_configs:
        raise ValueError("Configure at least one model in the 'models' list.")
    supported_providers = {"openai", "anthropic", "gemini", "ollama"}
    for model in model_configs:
        if model.provider not in supported_providers:
            raise ValueError(
                f"Unsupported provider '{model.provider}' for model '{model.name}'."
            )
        if model.max_tokens < 1:
            raise ValueError(f"max_tokens must be positive for model '{model.name}'.")
        if model.input_cost_per_million < 0 or model.output_cost_per_million < 0:
            raise ValueError(f"Token pricing cannot be negative for model '{model.name}'.")

    sample_size = int(evaluation.get("sample_size", 100))
    concurrency = int(evaluation.get("concurrency", 5))
    retries = int(evaluation.get("retries", 3))
    if sample_size < 1 or concurrency < 1 or retries < 0:
        raise ValueError("sample_size and concurrency must be positive; retries cannot be negative.")
    metrics = tuple(evaluation.get("metrics", ["exact_match", "rouge_l"]))
    supported_metrics = {"exact_match", "accuracy", "rouge_l"}
    if not metrics or set(metrics) - supported_metrics:
        raise ValueError(f"Metrics must be selected from {sorted(supported_metrics)}.")

    return EvaluationConfig(
        task=str(evaluation.get("task", "question_answering")),
        dataset=(root / paths.get("dataset", "examples/qa.csv")).resolve(),
        output_dir=(root / paths.get("output_dir", "results")).resolve(),
        cache_path=(root / paths.get("cache", ".cache/responses.sqlite3")).resolve(),
        sample_size=sample_size,
        seed=int(evaluation.get("seed", 42)),
        concurrency=concurrency,
        retries=retries,
        retry_backoff_seconds=float(evaluation.get("retry_backoff_seconds", 1)),
        timeout_seconds=float(evaluation.get("timeout_seconds", 60)),
        metrics=metrics,
        system_prompt=str(evaluation.get("system_prompt", "Answer the user accurately and concisely.")),
        models=model_configs,
    )


def get_api_key(model: ModelConfig) -> str:
    if not model.api_key_env:
        if model.provider == "ollama":
            return "ollama"
        raise ValueError(f"No api_key_env configured for model '{model.name}'.")
    key = os.getenv(model.api_key_env)
    if not key:
        raise ValueError(
            f"Missing API key environment variable {model.api_key_env} for model '{model.name}'."
        )
    return key
