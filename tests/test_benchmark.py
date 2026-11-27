import asyncio
import os
import tempfile
import unittest
from pathlib import Path

import httpx
import pandas as pd

from model_eval.benchmark import Benchmark, _rouge_l
from model_eval.cache import ResponseCache
from model_eval.config import EvaluationConfig, ModelConfig
from model_eval.providers import GenerationResult, ModelRunner


def make_config(root: Path, model: ModelConfig) -> EvaluationConfig:
    return EvaluationConfig(
        task="question_answering",
        dataset=root / "input.csv",
        output_dir=root / "results",
        cache_path=root / "cache.sqlite3",
        sample_size=10,
        seed=42,
        concurrency=2,
        retries=1,
        retry_backoff_seconds=0,
        timeout_seconds=2,
        metrics=("exact_match", "rouge_l"),
        system_prompt="Be concise.",
        models=(model,),
    )


class BenchmarkTests(unittest.TestCase):
    def test_included_question_answer_dataset_loads(self) -> None:
        dataset = Path(__file__).parents[1] / "examples" / "qa.csv"
        data = pd.read_csv(dataset)

        self.assertEqual(list(data.columns), ["id", "prompt", "reference_answer"])
        self.assertEqual(len(data), 8)
        self.assertEqual(
            data.loc[data["id"] == "boiling-water", "prompt"].iloc[0],
            "At sea level, at what temperature does water boil in Celsius?",
        )

    def test_text_metrics_normalize_and_score_token_overlap(self) -> None:
        self.assertEqual(Benchmark._score("exact_match", "A cat!", " a CAT "), 1.0)
        self.assertAlmostEqual(_rouge_l("a brown fox", "a fox"), 0.8)
        self.assertEqual(_rouge_l("", ""), 1.0)

    def test_benchmark_writes_comparison_error_rows_and_report(self) -> None:
        class FakeRunner:
            async def generate(self, model: ModelConfig, prompt: str) -> GenerationResult:
                return GenerationResult(
                    text="Paris" if prompt == "Capital of France?" else "",
                    input_tokens=5,
                    output_tokens=2,
                    latency_ms=12.5,
                    cached=False,
                    error="provider unavailable" if prompt == "Unavailable?" else None,
                )

            async def close(self) -> None:
                return None

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = pd.DataFrame([
                {"id": "paris", "prompt": "Capital of France?", "reference_answer": "Paris"},
                {"id": "unavailable", "prompt": "Unavailable?", "reference_answer": "Answer"},
            ])
            data.to_csv(root / "input.csv", index=False)
            model = ModelConfig(
                "test", "openai", "test-model", "TEST_API_KEY", None, 1, 2
            )
            config = make_config(root, model)
            comparison, examples = asyncio.run(Benchmark(config, FakeRunner()).run())

            self.assertEqual(comparison.loc[0, "success_rate"], 0.5)
            self.assertEqual(comparison.loc[0, "exact_match"], 1.0)
            failure = examples.loc[examples["example_id"] == "unavailable"].iloc[0]
            self.assertEqual(failure["status"], "error")
            self.assertTrue((root / "results" / "report.html").is_file())
            self.assertTrue((root / "results" / "metrics.png").is_file())

    def test_provider_retries_and_caches_successful_response(self) -> None:
        async def run_case(root: Path) -> None:
            calls = 0

            def handler(request: httpx.Request) -> httpx.Response:
                nonlocal calls
                calls += 1
                if calls == 1:
                    return httpx.Response(429, json={"error": "rate limited"})
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": "answer"}}],
                        "usage": {"prompt_tokens": 3, "completion_tokens": 1},
                    },
                )

            model = ModelConfig(
                "test", "openai", "test-model", "TEST_API_KEY", "https://example.test/v1", 1, 2
            )
            config = make_config(root, model)
            cache = ResponseCache(root / "cache.sqlite3")
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            runner = ModelRunner(config, cache, client)
            os.environ["TEST_API_KEY"] = "not-a-real-key"
            first = await runner.generate(model, "prompt")
            second = await runner.generate(model, "prompt")
            self.assertEqual(first.text, "answer")
            self.assertEqual(first.input_tokens, 3)
            self.assertEqual(calls, 2)
            self.assertTrue(second.cached)
            self.assertEqual(second.latency_ms, 0)
            cache.close()
            await client.aclose()

        with tempfile.TemporaryDirectory() as temporary:
            asyncio.run(run_case(Path(temporary)))


if __name__ == "__main__":
    unittest.main()
