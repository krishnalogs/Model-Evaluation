from __future__ import annotations

import asyncio
import logging
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .cache import ResponseCache
from .config import EvaluationConfig, ModelConfig
from .providers import GenerationResult, ModelRunner
from .reporting import write_report

logger = logging.getLogger(__name__)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def _rouge_l(reference: str, prediction: str) -> float:
    reference_tokens = _normalize(reference).split()
    prediction_tokens = _normalize(prediction).split()
    if not reference_tokens or not prediction_tokens:
        return float(not reference_tokens and not prediction_tokens)
    previous = [0] * (len(prediction_tokens) + 1)
    for reference_token in reference_tokens:
        current = [0]
        for index, prediction_token in enumerate(prediction_tokens, start=1):
            current.append(
                previous[index - 1] + 1
                if reference_token == prediction_token
                else max(previous[index], current[index - 1])
            )
        previous = current
    overlap = previous[-1]
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


class Benchmark:
    def __init__(
        self,
        config: EvaluationConfig,
        runner: ModelRunner | None = None,
    ) -> None:
        self.config = config
        self.cache = None if runner else ResponseCache(config.cache_path)
        self.runner = runner or ModelRunner(config, self.cache)

    async def run(self, input_path: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        try:
            return await self._run(input_path)
        finally:
            await self.runner.close()
            if self.cache is not None:
                self.cache.close()

    async def _run(self, input_path: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        dataset_path = Path(input_path).resolve() if input_path else self.config.dataset
        frame = pd.read_csv(dataset_path)
        missing_columns = {"prompt", "reference_answer"} - set(frame.columns)
        if missing_columns:
            raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}.")
        if frame.empty:
            raise ValueError("Dataset must contain at least one example.")
        if frame[["prompt", "reference_answer"]].isna().any().any():
            raise ValueError("Dataset prompt and reference_answer values cannot be empty.")

        sample_count = min(self.config.sample_size, len(frame))
        sample = frame.sample(n=sample_count, random_state=self.config.seed).reset_index(drop=True)
        records: list[dict[str, Any]] = []
        for model in self.config.models:
            logger.info("Evaluating %s on %d examples", model.name, sample_count)
            model_records = await asyncio.gather(
                *(self._evaluate_one(model, index, row) for index, row in sample.iterrows())
            )
            records.extend(model_records)

        examples = pd.DataFrame(records)
        comparison = self._summarize(examples)
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        examples.to_csv(self.config.output_dir / "per_example.csv", index=False)
        comparison.to_csv(self.config.output_dir / "comparison.csv", index=False)
        write_report(comparison, examples, self.config.output_dir, self.config.metrics)
        return comparison, examples

    async def _evaluate_one(
        self, model: ModelConfig, index: int, row: pd.Series
    ) -> dict[str, Any]:
        started = time.perf_counter()
        prompt = str(row["prompt"])
        reference = str(row["reference_answer"])
        result: GenerationResult = await self.runner.generate(model, prompt)
        elapsed_ms = (time.perf_counter() - started) * 1000
        row_id = row["id"] if "id" in row.index else index
        record: dict[str, Any] = {
            "example_id": row_id,
            "model_name": model.name,
            "prompt": prompt,
            "reference_answer": reference,
            "response": result.text,
            "status": "error" if result.error else "success",
            "error": result.error or "",
            "latency_ms": result.latency_ms,
            "cached": result.cached,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "cost_estimate_usd": self._cost(model, result),
        }
        for metric in self.config.metrics:
            record[metric] = self._score(metric, reference, result.text) if not result.error else None
        record["elapsed_ms"] = elapsed_ms
        return record

    @staticmethod
    def _cost(model: ModelConfig, result: GenerationResult) -> float | None:
        if result.input_tokens is None or result.output_tokens is None or result.error:
            return None
        return (
            result.input_tokens * model.input_cost_per_million
            + result.output_tokens * model.output_cost_per_million
        ) / 1_000_000

    @staticmethod
    def _score(metric: str, reference: str, prediction: str) -> float:
        if metric in {"exact_match", "accuracy"}:
            return float(_normalize(reference) == _normalize(prediction))
        if metric == "rouge_l":
            return _rouge_l(reference, prediction)
        raise ValueError(f"Unsupported metric '{metric}'.")

    def _summarize(self, examples: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for model in self.config.models:
            subset = examples[examples["model_name"] == model.name]
            successful = subset.loc[subset["status"] == "success"]
            row: dict[str, Any] = {
                "model_name": model.name,
                "provider": model.provider,
                "model_id": model.model,
                "examples": len(subset),
                "success_rate": float((subset["status"] == "success").mean()),
                "mean_latency_ms": float(
                    subset.loc[(subset["status"] == "success") & ~subset["cached"], "latency_ms"].mean()
                ) if ((subset["status"] == "success") & ~subset["cached"]).any() else None,
                "total_input_tokens": int(subset["input_tokens"].sum()),
                "total_output_tokens": int(subset["output_tokens"].sum()),
                "estimated_cost_usd": (
                    float(subset["cost_estimate_usd"].sum(min_count=1))
                    if subset["cost_estimate_usd"].notna().any() else None
                ),
                "usage_complete": bool(
                    len(successful) > 0
                    and successful[["input_tokens", "output_tokens"]].notna().all(axis=1).all()
                ),
            }
            for metric in self.config.metrics:
                row[metric] = (
                    float(subset[metric].mean()) if subset[metric].notna().any() else None
                )
            rows.append(row)
        return pd.DataFrame(rows)


def evaluate(config: EvaluationConfig, input_path: str | Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    return asyncio.run(Benchmark(config).run(input_path))
