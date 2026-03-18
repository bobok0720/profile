from __future__ import annotations

import io
import json
import urllib.error

import pytest

from kb_tree_profiler.embedder import CachedEmbedder, SentenceTransformersEmbedder, VoyageAIEmbedder, make_embedding_backend


def test_make_embedding_backend_sentence_transformers() -> None:
    backend = make_embedding_backend({"backend": "sentence_transformers", "model_name": "BAAI/bge-base-en-v1.5"})
    assert isinstance(backend, SentenceTransformersEmbedder)
    assert backend.model == "BAAI/bge-base-en-v1.5"


def test_make_embedding_backend_voyage() -> None:
    backend = make_embedding_backend({"backend": "voyage", "model_name": "voyage-3-large"})
    assert isinstance(backend, VoyageAIEmbedder)
    assert backend.model == "voyage-3-large"


def test_voyage_embedder_parses_embeddings_response(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self) -> bytes:
            payload = {
                "data": [
                    {"index": 1, "embedding": [0.3, 0.4]},
                    {"index": 0, "embedding": [0.1, 0.2]},
                ]
            }
            return json.dumps(payload).encode("utf-8")

    monkeypatch.setenv("VOYAGE_API_KEY", "test-key")
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=120: _Resp())

    embedder = VoyageAIEmbedder(model="voyage-3-large")
    vectors = embedder.embed_texts(["a", "b"])
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]


def test_voyage_embedder_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    embedder = VoyageAIEmbedder(model="voyage-3-large")
    with pytest.raises(RuntimeError, match="VOYAGE_API_KEY"):
        embedder.embed_texts(["a"])


def test_cached_embedder_batches_requests(tmp_path) -> None:
    class _Backend:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def model_name(self) -> str:
            return "fake-backend"

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            self.calls.append(len(texts))
            return [[float(len(text))] for text in texts]

    backend = _Backend()
    embedder = CachedEmbedder(backend=backend, cache_path=str(tmp_path / "embeddings.sqlite"), batch_size=2)

    values = ["aa", "bbb", "c", "dddd", "eeeee"]
    vectors = embedder.embed_texts(values)
    assert len(vectors) == len(values)
    assert backend.calls == [2, 2, 1]

    _ = embedder.embed_texts(values)
    assert backend.calls == [2, 2, 1]


def test_voyage_embedder_retries_429(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self) -> bytes:
            payload = {"data": [{"index": 0, "embedding": [0.1, 0.2]}]}
            return json.dumps(payload).encode("utf-8")

    attempts = {"count": 0}
    sleeps: list[float] = []

    def _fake_urlopen(req, timeout=120):
        if attempts["count"] == 0:
            attempts["count"] += 1
            raise urllib.error.HTTPError(
                req.full_url,
                429,
                "Too Many Requests",
                {"Retry-After": "0"},
                io.BytesIO(
                    b'{"detail":"You have reduced rate limits of 3 RPM and 10K TPM. Add a payment method."}'
                ),
            )
        return _Resp()

    monkeypatch.setenv("VOYAGE_API_KEY", "test-key")
    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    monkeypatch.setattr("time.sleep", lambda seconds: sleeps.append(seconds))

    embedder = VoyageAIEmbedder(model="voyage-3-large", max_retries=2, retry_backoff_seconds=0.0)
    vectors = embedder.embed_texts(["hello"])
    assert vectors == [[0.1, 0.2]]
    assert attempts["count"] == 1
    assert sleeps
    assert sleeps[0] >= 20.0
