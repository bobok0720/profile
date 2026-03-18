from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib import request

import pytest

from kb_tree_profiler.config import load_config
from kb_tree_profiler.qa_service import (
    BadRequestError,
    MissingAPIKeyError,
    QAService,
    RetrievalResult,
    RetrievedChunk,
    _make_handler,
)


def _write_run_artifacts(base_dir: Path) -> tuple[Path, str]:
    out_dir = base_dir / "out"
    runs_dir = out_dir / "runs"
    run_id = "20260315-120000--test-paper"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    chunks = [
        {
            "chunk_id": "chunk_a",
            "doc_id": "doc_1",
            "doc_title": "Doc 1",
            "section_path": ["Introduction"],
            "text": "Cats are mammals and they purr when content.",
        },
        {
            "chunk_id": "chunk_b",
            "doc_id": "doc_1",
            "doc_title": "Doc 1",
            "section_path": ["Results"],
            "text": "Dogs are domesticated mammals.",
        },
    ]
    with (run_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for row in chunks:
            f.write(json.dumps(row) + "\n")

    tree = {
        "root_node_id": "node_root",
        "levels": 1,
        "nodes": [
            {
                "node_id": "node_root",
                "level": 0,
                "parent_id": None,
                "children_ids": [],
                "summary": "animals",
                "keywords": ["cats", "dogs"],
                "centroid_vector": [0.1, 0.2],
                "representative_chunk_ids": ["chunk_a"],
                "chunk_count": 2,
                "doc_count": 1,
                "cohesion_score": 0.5,
            }
        ],
        "stats": {},
    }
    (run_dir / "tree_profile.json").write_text(json.dumps(tree), encoding="utf-8")

    index_payload = [
        {
            "run_id": run_id,
            "paper_slug": "test-paper",
            "source_path": "/tmp/test-paper.txt",
            "output_dir": run_dir.as_posix(),
            "created_at": "2026-03-15T12:00:00+00:00",
            "status": "success",
        }
    ]
    (runs_dir / "index.json").write_text(json.dumps(index_payload), encoding="utf-8")
    return out_dir, run_id


def _write_config(tmp_path: Path, out_dir: Path) -> Path:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
output:
  dir: "{out_dir.as_posix()}"
  runs_dir: "{(out_dir / "runs").as_posix()}"
qa:
  enabled: true
  api_host: "127.0.0.1"
  api_port: 0
embedding:
  cache_path: "{(tmp_path / "embeddings.sqlite").as_posix()}"
""",
        encoding="utf-8",
    )
    return cfg_path


def test_qa_service_happy_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    out_dir, run_id = _write_run_artifacts(tmp_path)
    cfg = load_config(_write_config(tmp_path, out_dir))
    service = QAService(cfg)

    monkeypatch.setattr(service.responder, "answer", lambda query, context_chunks: "Cats are mammals [chunk_a].")

    status, payload = service.ask({"query": "what are cats", "run_id": run_id, "top_k": 2})
    assert status == 200
    assert payload["insufficient_context"] is False
    assert "chunk_a" in payload["answer"]
    assert len(payload["citations"]) >= 1
    assert payload["retrieval"]["run_id"] == run_id
    assert payload["retrieval"]["embedding_model"] == cfg.embedding["model_name"]


def test_qa_service_missing_run(tmp_path: Path) -> None:
    out_dir, _ = _write_run_artifacts(tmp_path)
    cfg = load_config(_write_config(tmp_path, out_dir))
    service = QAService(cfg)

    with pytest.raises(BadRequestError):
        service.ask({"query": "hello", "run_id": "does-not-exist"})


def test_qa_service_missing_openai_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    out_dir, run_id = _write_run_artifacts(tmp_path)
    cfg = load_config(_write_config(tmp_path, out_dir))
    service = QAService(cfg)

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        service.ask({"query": "cats mammals", "run_id": run_id, "top_k": 2})


def test_qa_service_insufficient_context(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    out_dir, run_id = _write_run_artifacts(tmp_path)
    cfg = load_config(_write_config(tmp_path, out_dir))
    service = QAService(cfg)

    low_confidence = RetrievalResult(
        chunks=[RetrievedChunk(chunk_id="chunk_a", doc_title="Doc 1", section="Introduction", snippet="...", score=0.01)],
        candidate_count=2,
        model_name=cfg.embedding["model_name"],
    )
    monkeypatch.setattr(
        service.retriever,
        "retrieve",
        lambda run_id, query, top_k, model_name=None: low_confidence,
    )

    status, payload = service.ask({"query": "unrelated", "run_id": run_id})
    assert status == 200
    assert payload["insufficient_context"] is True
    assert "Insufficient context" in payload["answer"]


def test_qa_service_embedding_model_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    out_dir, run_id = _write_run_artifacts(tmp_path)
    cfg = load_config(_write_config(tmp_path, out_dir))
    service = QAService(cfg)
    requested_models: list[str | None] = []

    def fake_retrieve(run_id: str, query: str, top_k: int, model_name: str | None = None) -> RetrievalResult:
        requested_models.append(model_name)
        effective_model = model_name or cfg.embedding["model_name"]
        return RetrievalResult(
            chunks=[RetrievedChunk(chunk_id="chunk_a", doc_title="Doc 1", section="Introduction", snippet="...", score=0.92)],
            candidate_count=2,
            model_name=effective_model,
        )

    monkeypatch.setattr(service.retriever, "retrieve", fake_retrieve)
    monkeypatch.setattr(service.responder, "answer", lambda query, context_chunks: "Cats are mammals [chunk_a].")

    status, payload = service.ask(
        {
            "query": "what are cats",
            "run_id": run_id,
            "embedding_model": "intfloat/e5-mistral-7b-instruct",
        }
    )
    assert status == 200
    assert requested_models == ["intfloat/e5-mistral-7b-instruct"]
    assert payload["retrieval"]["embedding_model"] == "intfloat/e5-mistral-7b-instruct"


def test_qa_service_supports_corpus_runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    out_dir, run_id = _write_run_artifacts(tmp_path)
    runs_dir = out_dir / "runs"
    run_dir = runs_dir / run_id

    chunks = [
        {
            "chunk_id": "chunk_a",
            "doc_id": "doc_1",
            "doc_source_path": "/tmp/doc-1.txt",
            "doc_title": "Doc 1",
            "section_path": ["Introduction"],
            "text": "Cats are mammals and they purr when content.",
        },
        {
            "chunk_id": "chunk_b",
            "doc_id": "doc_2",
            "doc_source_path": "/tmp/doc-2.txt",
            "doc_title": "Doc 2",
            "section_path": ["Results"],
            "text": "Dogs are domesticated mammals.",
        },
    ]
    with (run_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for row in chunks:
            f.write(json.dumps(row) + "\n")

    (runs_dir / "index.json").write_text(
        json.dumps(
            [
                {
                    "run_id": run_id,
                    "paper_slug": "research-corpus",
                    "source_path": str((tmp_path / "docs").resolve()),
                    "output_dir": run_dir.as_posix(),
                    "created_at": "2026-03-15T12:00:00+00:00",
                    "run_type": "corpus",
                    "document_count": 2,
                    "status": "success",
                }
            ]
        ),
        encoding="utf-8",
    )

    cfg = load_config(_write_config(tmp_path, out_dir))
    service = QAService(cfg)
    monkeypatch.setattr(service.responder, "answer", lambda query, context_chunks: "Cats and dogs are mammals [chunk_a][chunk_b].")

    status, payload = service.ask({"query": "which animals are mammals", "run_id": run_id, "top_k": 2})
    assert status == 200
    assert payload["insufficient_context"] is False
    assert payload["retrieval"]["run_id"] == run_id
    cited_chunks = {citation["chunk_id"] for citation in payload["citations"]}
    assert "chunk_a" in cited_chunks
    assert "chunk_b" in cited_chunks


def test_health_endpoint(tmp_path: Path) -> None:
    out_dir, _ = _write_run_artifacts(tmp_path)
    cfg = load_config(_write_config(tmp_path, out_dir))
    service = QAService(cfg)
    handler = _make_handler(service)

    from http.server import ThreadingHTTPServer

    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/health"
        with request.urlopen(url) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["status"] == "ok"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
