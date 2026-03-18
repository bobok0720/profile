from __future__ import annotations

import json
import os
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config, load_config
from .embedder import CachedEmbedder, make_embedding_backend

MIN_RELEVANCE_SCORE = 0.2


class QAError(Exception):
    status_code = 500

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class BadRequestError(QAError):
    status_code = 400


class MissingAPIKeyError(QAError):
    status_code = 500


class UpstreamProviderError(QAError):
    status_code = 502


@dataclass(slots=True)
class RetrievedChunk:
    chunk_id: str
    doc_title: str
    section: str
    snippet: str
    score: float


@dataclass(slots=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]
    candidate_count: int
    model_name: str = ""


class QARetriever:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.default_model_name = str(config.embedding.get("model_name", "BAAI/bge-large-en-v1.5"))
        self.embedding_backend = str(config.embedding.get("backend", "sentence_transformers")).strip().lower()
        self.cache_path = str(config.embedding.get("cache_path", ".cache/embeddings.sqlite"))
        self._embedders: dict[str, CachedEmbedder] = {}
        self.max_chunk_chars = int(config.qa.get("max_chunk_chars", 900))

    def retrieve(self, run_id: str, query: str, top_k: int, model_name: str | None = None) -> RetrievalResult:
        active_model_name = (model_name or self.default_model_name).strip() or self.default_model_name
        query_embedder = self._get_embedder(active_model_name, purpose="query")
        document_embedder = self._get_embedder(active_model_name, purpose="document")

        run_dir = self._resolve_run_dir(run_id)
        chunks = self._load_chunks(run_dir)
        if not chunks:
            return RetrievalResult(chunks=[], candidate_count=0, model_name=active_model_name)

        representative_chunk_ids = self._load_representative_chunk_ids(run_dir)
        query_text = self._format_query_text(query, active_model_name)
        texts = [self._format_passage_text(item["text"], active_model_name) for item in chunks]
        query_vec = np.asarray(query_embedder.embed_texts([query_text])[0], dtype=float)
        chunk_vecs = np.asarray(document_embedder.embed_texts(texts), dtype=float)

        if chunk_vecs.ndim != 2 or chunk_vecs.shape[0] == 0:
            return RetrievalResult(chunks=[], candidate_count=0, model_name=active_model_name)

        query_norm = float(np.linalg.norm(query_vec)) + 1e-12
        chunk_norms = np.linalg.norm(chunk_vecs, axis=1) + 1e-12
        scores = (chunk_vecs @ query_vec) / (chunk_norms * query_norm)

        ranked: list[tuple[float, dict[str, Any]]] = []
        for idx, score in enumerate(scores.tolist()):
            chunk = chunks[idx]
            score_value = float(score)
            if chunk["chunk_id"] in representative_chunk_ids:
                score_value += 0.03
            ranked.append((score_value, chunk))

        ranked.sort(key=lambda item: (-item[0], item[1]["chunk_id"]))
        top = ranked[: max(1, top_k)]

        retrieved = [
            RetrievedChunk(
                chunk_id=chunk["chunk_id"],
                doc_title=chunk["doc_title"],
                section=chunk["section"],
                snippet=self._clip(chunk["text"], self.max_chunk_chars),
                score=round(score, 6),
            )
            for score, chunk in top
        ]
        return RetrievalResult(chunks=retrieved, candidate_count=len(chunks), model_name=active_model_name)

    def _get_embedder(self, model_name: str, purpose: str) -> CachedEmbedder:
        key = f"{purpose}:{model_name}"
        existing = self._embedders.get(key)
        if existing is not None:
            return existing
        input_type = ""
        if self.embedding_backend in {"voyage", "voyageai", "voyage_ai"}:
            input_type = "query" if purpose == "query" else "document"
        embedder = CachedEmbedder(
            backend=make_embedding_backend(self.config.embedding, model_name=model_name, input_type=input_type),
            cache_path=self.cache_path,
            batch_size=int(self.config.embedding.get("batch_size", 16)),
        )
        self._embedders[key] = embedder
        return embedder

    def _format_query_text(self, query: str, model_name: str) -> str:
        if self.embedding_backend not in {"sentence_transformers", "sentence-transformers", "local"}:
            return query
        lowered = model_name.lower()
        if "e5-mistral-7b-instruct" in lowered:
            instruction = str(
                self.config.embedding.get(
                    "e5_mistral_query_instruction",
                    "Given a user question, retrieve passages that answer it.",
                )
            ).strip()
            return f"Instruct: {instruction}\nQuery: {query}"
        if "e5" in lowered:
            return f"query: {query}"
        return query

    def _format_passage_text(self, text: str, model_name: str) -> str:
        if self.embedding_backend not in {"sentence_transformers", "sentence-transformers", "local"}:
            return text
        lowered = model_name.lower()
        if "e5-mistral-7b-instruct" in lowered:
            return text
        if "e5" in lowered:
            return f"passage: {text}"
        return text

    def _resolve_run_dir(self, run_id: str) -> Path:
        if not run_id:
            raise BadRequestError("run_id is required.")

        if run_id == "__legacy__":
            return Path(str(self.config.output.get("dir", "out"))).resolve()

        runs_dir = Path(str(self.config.output.get("runs_dir", "out/runs"))).resolve()
        index_path = runs_dir / "index.json"
        if not index_path.exists():
            raise BadRequestError(f"Run index not found at {index_path}.")

        try:
            records = json.loads(index_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise BadRequestError(f"Failed to parse run index: {exc}") from exc

        if not isinstance(records, list):
            raise BadRequestError("Run index payload is invalid.")

        for record in records:
            if not isinstance(record, dict):
                continue
            if record.get("run_id") != run_id:
                continue
            if record.get("status") != "success":
                raise BadRequestError(f"Run '{run_id}' exists but is not successful.")
            out = record.get("output_dir")
            if not isinstance(out, str) or not out.strip():
                raise BadRequestError(f"Run '{run_id}' has invalid output_dir.")
            return Path(out).resolve()

        raise BadRequestError(f"Run '{run_id}' not found in run index.")

    def _load_chunks(self, run_dir: Path) -> list[dict[str, Any]]:
        chunks_path = run_dir / str(self.config.output.get("chunks_file", "chunks.jsonl"))
        if not chunks_path.exists():
            raise BadRequestError(f"chunks file not found for run: {chunks_path}")

        chunks: list[dict[str, Any]] = []
        for line in chunks_path.read_text(encoding="utf-8").splitlines():
            raw = line.strip()
            if not raw:
                continue
            try:
                payload = json.loads(raw)
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            chunk_id = payload.get("chunk_id")
            text = payload.get("text")
            if not isinstance(chunk_id, str) or not isinstance(text, str):
                continue
            section_path = payload.get("section_path")
            section = " / ".join(section_path) if isinstance(section_path, list) else ""
            if not section:
                section = str(payload.get("subsection") or payload.get("major_section") or "Unknown section")
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": text,
                    "doc_title": str(payload.get("doc_title") or payload.get("doc_id") or "Unknown document"),
                    "section": section,
                }
            )
        return chunks

    def _load_representative_chunk_ids(self, run_dir: Path) -> set[str]:
        tree_path = run_dir / str(self.config.output.get("tree_profile_file", "tree_profile.json"))
        if not tree_path.exists():
            return set()
        try:
            payload = json.loads(tree_path.read_text(encoding="utf-8"))
        except Exception:
            return set()
        if not isinstance(payload, dict):
            return set()
        nodes = payload.get("nodes")
        if not isinstance(nodes, list):
            return set()
        out: set[str] = set()
        for node in nodes:
            if not isinstance(node, dict):
                continue
            rep = node.get("representative_chunk_ids")
            if not isinstance(rep, list):
                continue
            for chunk_id in rep:
                if isinstance(chunk_id, str):
                    out.add(chunk_id)
        return out

    @staticmethod
    def _clip(text: str, max_chars: int) -> str:
        normalized = " ".join(text.split())
        if len(normalized) <= max_chars:
            return normalized
        return f"{normalized[: max_chars - 3]}..."


class QAResponder:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.model = str(config.qa.get("openai_model", "gpt-4.1-mini"))
        self.api_base_url = str(config.qa.get("api_base_url", "")).strip()
        self.max_output_tokens = int(config.qa.get("answer_max_output_tokens", 700))
        self.timeout_seconds = int(config.qa.get("request_timeout_seconds", 60))

    def answer(self, query: str, context_chunks: list[RetrievedChunk]) -> str:
        api_key = (os.getenv("OPENAI_API_KEY", "").strip() or os.getenv("DASHSCOPE_API_KEY", "").strip())
        if not api_key:
            raise MissingAPIKeyError("OPENAI_API_KEY or DASHSCOPE_API_KEY is required for QA answering.")

        context_lines: list[str] = []
        for idx, chunk in enumerate(context_chunks, start=1):
            context_lines.append(
                f"[{idx}] chunk_id={chunk.chunk_id}\n"
                f"doc_title={chunk.doc_title}\n"
                f"section={chunk.section}\n"
                f"text={chunk.snippet}"
            )
        context_block = "\n\n".join(context_lines)

        prompt = (
            "You are a strict retrieval-grounded assistant.\n"
            "Use ONLY the provided context chunks.\n"
            "If the context is insufficient, say so explicitly.\n"
            "When you make a claim, cite chunk ids like [chunk_id].\n\n"
            f"User question:\n{query}\n\n"
            f"Retrieved context:\n{context_block}\n\n"
            "Return a concise complete answer."
        )

        try:
            from openai import OpenAI

            base_url = self.api_base_url or os.getenv("OPENAI_BASE_URL", "").strip() or None
            client = OpenAI(api_key=api_key, base_url=base_url, timeout=self.timeout_seconds)
            resp = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a strict retrieval-grounded assistant."},
                    {"role": "user", "content": prompt},
                ],
                modalities=["text"],
                max_tokens=self.max_output_tokens,
            )
            choice = resp.choices[0] if resp.choices else None
            content = choice.message.content if choice and choice.message else ""
            if isinstance(content, list):
                parts = [str(part.get("text", "")) for part in content if isinstance(part, dict)]
                text = "".join(parts).strip()
            else:
                text = (content or "").strip()
            if text:
                return text
            raise UpstreamProviderError("LLM returned empty output.")
        except QAError:
            raise
        except Exception as exc:
            raise UpstreamProviderError(f"LLM request failed: {exc}") from exc


class QAService:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.retriever = QARetriever(config)
        self.responder = QAResponder(config)

    def health_payload(self) -> dict[str, Any]:
        return {"status": "ok", "service": "kb-profile-qa"}

    def ask(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        query = payload.get("query")
        run_id = payload.get("run_id")
        requested_top_k = payload.get("top_k", int(self.config.qa.get("top_k", 8)))
        requested_model = payload.get("embedding_model")

        if not isinstance(query, str) or not query.strip():
            raise BadRequestError("query must be a non-empty string.")
        if not isinstance(run_id, str) or not run_id.strip():
            raise BadRequestError("run_id must be a non-empty string.")

        top_k = int(requested_top_k) if isinstance(requested_top_k, (int, float, str)) else 8
        top_k = max(1, min(top_k, 32))

        embedding_model = self._normalize_optional_model_name(requested_model)

        retrieval = (
            self.retriever.retrieve(run_id=run_id, query=query, top_k=top_k, model_name=embedding_model)
            if embedding_model
            else self.retriever.retrieve(run_id=run_id, query=query, top_k=top_k)
        )
        citations = self._build_citations(retrieval.chunks)

        if not retrieval.chunks or retrieval.chunks[0].score < MIN_RELEVANCE_SCORE:
            response: dict[str, Any] = {
                "answer": "Insufficient context in the selected run to answer this query confidently.",
                "citations": citations,
                "retrieval": {
                    "top_k": top_k,
                    "candidate_count": retrieval.candidate_count,
                    "run_id": run_id,
                    "embedding_model": retrieval.model_name or embedding_model or self.retriever.default_model_name,
                },
                "insufficient_context": True,
            }
            return (200, response)

        context_limit = max(1, int(self.config.qa.get("max_context_chunks", 8)))
        context_chunks = retrieval.chunks[:context_limit]
        answer = self.responder.answer(query=query, context_chunks=context_chunks)
        response = {
            "answer": answer,
            "citations": citations,
            "retrieval": {
                "top_k": top_k,
                "candidate_count": retrieval.candidate_count,
                "run_id": run_id,
                "embedding_model": retrieval.model_name or embedding_model or self.retriever.default_model_name,
            },
            "insufficient_context": False,
        }
        return (200, response)

    @staticmethod
    def _build_citations(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": chunk.chunk_id,
                "doc_title": chunk.doc_title,
                "snippet": chunk.snippet,
                "score": chunk.score,
            }
            for chunk in chunks
        ]

    @staticmethod
    def _normalize_optional_model_name(value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise BadRequestError("embedding_model must be a non-empty string when provided.")
        normalized = value.strip()
        if not normalized:
            raise BadRequestError("embedding_model must be a non-empty string when provided.")
        return normalized

def _make_handler(service: QAService):
    class QARequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._send_json(200, {})

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, service.health_payload())
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/ask":
                self._send_json(404, {"error": "Not found"})
                return

            content_length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(content_length) if content_length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("JSON payload must be an object.")
                status_code, response = service.ask(payload)
                self._send_json(status_code, response)
            except QAError as exc:
                self._send_json(exc.status_code, {"error": exc.message})
            except Exception as exc:
                self._send_json(500, {"error": f"Unhandled server error: {exc}"})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return QARequestHandler


def run_qa_server(config_path: str) -> None:
    config = load_config(config_path)
    if not bool(config.qa.get("enabled", True)):
        raise RuntimeError("QA service is disabled by config.qa.enabled=false")

    host = str(config.qa.get("api_host", "127.0.0.1"))
    port = int(config.qa.get("api_port", 8787))
    service = QAService(config)
    handler = _make_handler(service)

    with HTTPServer((host, port), handler) as server:
        print(f"QA server listening on http://{host}:{port}")
        server.serve_forever()
