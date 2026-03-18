from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class EmbeddingBackend(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def model_name(self) -> str: ...


@dataclass(slots=True)
class SentenceTransformersEmbedder:
    model: str
    _model: object | None = field(default=None, init=False, repr=False)

    def _load(self) -> None:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model)

    def model_name(self) -> str:
        return self.model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        try:
            self._load()
            vectors = self._model.encode(texts, normalize_embeddings=True)
            return [list(map(float, v)) for v in vectors]
        except Exception:
            # Deterministic fallback for environments without heavy ML deps.
            return [_hash_embedding(t) for t in texts]


@dataclass(slots=True)
class VoyageAIEmbedder:
    model: str
    api_key: str = ""
    api_base_url: str = "https://api.voyageai.com/v1/embeddings"
    input_type: str = ""
    request_timeout_seconds: float = 120.0
    max_retries: int = 8
    min_seconds_between_requests: float = 0.0
    retry_backoff_seconds: float = 2.0
    max_retry_backoff_seconds: float = 60.0
    _last_request_monotonic: float = field(default=0.0, init=False, repr=False)

    def model_name(self) -> str:
        input_suffix = self.input_type.strip() or "default"
        return f"voyage:{self.model}:{input_suffix}"

    def _resolve_api_key(self) -> str:
        key = self.api_key.strip() or os.getenv("VOYAGE_API_KEY", "").strip()
        if not key:
            raise RuntimeError("VOYAGE_API_KEY is required when embedding.backend is set to 'voyage'.")
        return key

    def _wait_for_rpm_window(self) -> None:
        min_gap = max(0.0, float(self.min_seconds_between_requests))
        if min_gap <= 0:
            return
        if self._last_request_monotonic <= 0:
            return
        elapsed = time.monotonic() - self._last_request_monotonic
        wait_seconds = min_gap - elapsed
        if wait_seconds > 0:
            time.sleep(wait_seconds)

    def _retry_delay_seconds(self, attempt: int, detail: str, retry_after: str | None) -> float:
        backoff_base = max(0.0, float(self.retry_backoff_seconds))
        max_backoff = max(backoff_base, float(self.max_retry_backoff_seconds))
        delay = min(backoff_base * (2**attempt), max_backoff)

        if retry_after:
            try:
                delay = max(delay, float(retry_after))
            except Exception:
                pass

        # Voyage 429 payloads often include "3 RPM"; derive a safe interval when present.
        rpm_match = re.search(r"(\d+)\s*RPM", detail, flags=re.IGNORECASE)
        if rpm_match:
            try:
                rpm = int(rpm_match.group(1))
                if rpm > 0:
                    delay = max(delay, 60.0 / rpm)
            except Exception:
                pass

        return max(0.0, delay)

    def _post_json(self, payload: dict[str, Any]) -> str:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.api_base_url,
            data=body,
            headers={
                "Authorization": f"Bearer {self._resolve_api_key()}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        retries = max(0, int(self.max_retries))
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            self._wait_for_rpm_window()
            try:
                with urllib.request.urlopen(req, timeout=float(self.request_timeout_seconds)) as resp:
                    self._last_request_monotonic = time.monotonic()
                    return resp.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                self._last_request_monotonic = time.monotonic()
                detail = exc.read().decode("utf-8", errors="replace")
                retriable = exc.code in {408, 409, 425, 429, 500, 502, 503, 504}
                if retriable and attempt < retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers is not None else None
                    time.sleep(self._retry_delay_seconds(attempt, detail, retry_after))
                    continue
                raise RuntimeError(f"Voyage embeddings request failed: HTTP {exc.code}: {detail}") from exc
            except Exception as exc:
                self._last_request_monotonic = time.monotonic()
                last_error = exc
                if attempt < retries:
                    time.sleep(self._retry_delay_seconds(attempt, "", None))
                    continue
                break

        if last_error is not None:
            raise RuntimeError(f"Voyage embeddings request failed: {last_error}") from last_error
        raise RuntimeError("Voyage embeddings request failed unexpectedly.")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        payload: dict[str, Any] = {"input": texts, "model": self.model}
        input_type = self.input_type.strip()
        if input_type:
            payload["input_type"] = input_type
        raw = self._post_json(payload)

        try:
            parsed = json.loads(raw)
        except Exception as exc:
            raise RuntimeError(f"Voyage embeddings response was not valid JSON: {exc}") from exc

        vectors: list[tuple[int, list[float]]] = []
        data_rows = parsed.get("data")
        if isinstance(data_rows, list):
            for idx, row in enumerate(data_rows):
                if isinstance(row, dict) and isinstance(row.get("embedding"), list):
                    row_idx = int(row.get("index", idx)) if isinstance(row.get("index", idx), int | float) else idx
                    vectors.append((row_idx, [float(x) for x in row["embedding"]]))
                elif isinstance(row, list):
                    vectors.append((idx, [float(x) for x in row]))
        elif isinstance(parsed.get("embeddings"), list):
            vectors = [(idx, [float(x) for x in emb]) for idx, emb in enumerate(parsed["embeddings"]) if isinstance(emb, list)]

        if not vectors:
            raise RuntimeError("Voyage embeddings response did not include embedding vectors.")

        vectors.sort(key=lambda item: item[0])
        ordered = [vec for _, vec in vectors]
        if len(ordered) != len(texts):
            raise RuntimeError(
                f"Voyage embeddings returned {len(ordered)} vectors for {len(texts)} texts; cannot proceed safely."
            )
        return ordered


@dataclass(slots=True)
class CacheStats:
    hits: int = 0
    misses: int = 0


class EmbeddingCache:
    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                cache_key TEXT PRIMARY KEY,
                vector_json TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def get(self, key: str) -> list[float] | None:
        cur = self.conn.execute("SELECT vector_json FROM embeddings WHERE cache_key = ?", (key,))
        row = cur.fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def set(self, key: str, vector: list[float]) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO embeddings(cache_key, vector_json) VALUES(?, ?)",
            (key, json.dumps(vector)),
        )

    def commit(self) -> None:
        self.conn.commit()


class CachedEmbedder:
    def __init__(self, backend: EmbeddingBackend, cache_path: str, batch_size: int = 16) -> None:
        self.backend = backend
        self.cache = EmbeddingCache(cache_path)
        self.stats = CacheStats()
        self.batch_size = max(1, int(batch_size))

    def _key(self, text: str) -> str:
        payload = f"{self.backend.model_name()}::{text}".encode("utf-8")
        return hashlib.sha1(payload).hexdigest()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float] | None] = [None] * len(texts)
        pending_idx: list[int] = []
        pending_texts: list[str] = []

        for idx, text in enumerate(texts):
            key = self._key(text)
            vec = self.cache.get(key)
            if vec is None:
                self.stats.misses += 1
                pending_idx.append(idx)
                pending_texts.append(text)
            else:
                self.stats.hits += 1
                out[idx] = vec

        if pending_texts:
            for start in range(0, len(pending_texts), self.batch_size):
                batch_idx = pending_idx[start : start + self.batch_size]
                batch_texts = pending_texts[start : start + self.batch_size]
                vectors = self.backend.embed_texts(batch_texts)
                if len(vectors) != len(batch_texts):
                    raise RuntimeError(
                        f"Embedding backend returned {len(vectors)} vectors for {len(batch_texts)} texts."
                    )
                for idx, text, vec in zip(batch_idx, batch_texts, vectors, strict=True):
                    self.cache.set(self._key(text), vec)
                    out[idx] = vec
            self.cache.commit()

        vectors = [v if v is not None else _hash_embedding("") for v in out]
        return _coerce_same_dimension(vectors)


def make_embedding_backend(embedding_cfg: dict[str, Any], model_name: str | None = None, input_type: str = "") -> EmbeddingBackend:
    backend = str(embedding_cfg.get("backend", "sentence_transformers")).strip().lower()
    model = str(model_name or embedding_cfg.get("model_name", "BAAI/bge-large-en-v1.5")).strip()
    if not model:
        raise ValueError("embedding.model_name must be a non-empty string.")

    if backend in {"sentence_transformers", "sentence-transformers", "local"}:
        return SentenceTransformersEmbedder(model=model)

    if backend in {"voyage", "voyageai", "voyage_ai"}:
        cfg_input_type = str(embedding_cfg.get("input_type", "")).strip()
        resolved_input_type = input_type.strip() or cfg_input_type
        return VoyageAIEmbedder(
            model=model,
            api_key=str(embedding_cfg.get("api_key", "")).strip(),
            api_base_url=str(embedding_cfg.get("api_base_url", "https://api.voyageai.com/v1/embeddings")).strip()
            or "https://api.voyageai.com/v1/embeddings",
            input_type=resolved_input_type,
            request_timeout_seconds=float(embedding_cfg.get("request_timeout_seconds", 120)),
            max_retries=int(embedding_cfg.get("voyage_max_retries", 8)),
            min_seconds_between_requests=float(embedding_cfg.get("voyage_min_seconds_between_requests", 0)),
            retry_backoff_seconds=float(embedding_cfg.get("voyage_retry_backoff_seconds", 2)),
            max_retry_backoff_seconds=float(embedding_cfg.get("voyage_max_retry_backoff_seconds", 60)),
        )

    raise ValueError(f"Unsupported embedding backend: {backend}")


def _hash_embedding(text: str, dim: int = 384) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim)
    vec /= np.linalg.norm(vec) + 1e-12
    return vec.astype(float).tolist()


def _coerce_same_dimension(vectors: list[list[float]]) -> list[list[float]]:
    if not vectors:
        return vectors
    counts: dict[int, int] = {}
    for vec in vectors:
        counts[len(vec)] = counts.get(len(vec), 0) + 1
    target_dim = sorted(counts.items(), key=lambda kv: (-kv[1], -kv[0]))[0][0]
    coerced: list[list[float]] = []
    for vec in vectors:
        if len(vec) == target_dim:
            coerced.append(vec)
        elif len(vec) > target_dim:
            coerced.append(vec[:target_dim])
        else:
            coerced.append(vec + [0.0] * (target_dim - len(vec)))
    return coerced
