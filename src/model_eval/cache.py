from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import ModelConfig


@dataclass(frozen=True)
class CachedGeneration:
    text: str
    input_tokens: int | None
    output_tokens: int | None


class ResponseCache:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS generations (
                cache_key TEXT PRIMARY KEY,
                response TEXT NOT NULL,
                input_tokens INTEGER,
                output_tokens INTEGER
            )
            """
        )
        self.connection.commit()

    @staticmethod
    def key_for(model: ModelConfig, system_prompt: str, prompt: str) -> str:
        payload = {
            "model": asdict(model),
            "system_prompt": system_prompt,
            "prompt": prompt,
        }
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def get(self, cache_key: str) -> CachedGeneration | None:
        row = self.connection.execute(
            "SELECT response, input_tokens, output_tokens FROM generations WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        return CachedGeneration(*row) if row else None

    def put(self, cache_key: str, result: CachedGeneration) -> None:
        self.connection.execute(
            """
            INSERT OR REPLACE INTO generations
                (cache_key, response, input_tokens, output_tokens)
            VALUES (?, ?, ?, ?)
            """,
            (cache_key, result.text, result.input_tokens, result.output_tokens),
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()
