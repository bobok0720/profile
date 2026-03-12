from __future__ import annotations

import hashlib
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .chunker import build_chunks
from .config import Config
from .embedder import CachedEmbedder, SentenceTransformersEmbedder
from .exporters import (
    append_run_index,
    export_build_report,
    export_cluster_points,
    export_chunks_jsonl,
    export_leaf_nodes,
    export_tree_profile,
    export_vector_clusters,
    read_run_index,
    update_latest_pointer,
)
from .ingest import ingest_documents
from .leaf_builder import build_leaf_nodes
from .parser import parse_documents
from .schemas import BuildReport, Chunk, Document, Node, TreeProfile
from .summarizer import HuggingFaceSummarizer, OpenAISummarizer
from .tree_builder import build_tree


def _max_allowed_tokens(chunk: Chunk, chunk_cfg: dict[str, Any]) -> int:
    if chunk.chunk_type == "tables":
        return int(chunk_cfg.get("table_max_tokens", chunk_cfg.get("max_tokens_per_chunk", 400)))
    if chunk.chunk_type == "figures_captions":
        return int(chunk_cfg.get("caption_max_tokens", 140))
    if chunk.chunk_type == "references":
        return int(chunk_cfg.get("reference_max_tokens", 160))
    if chunk.chunk_type == "code_pseudocode":
        return int(chunk_cfg.get("code_max_tokens", 260))
    if chunk.chunk_type == "heading":
        return int(chunk_cfg.get("heading_max_tokens", 80))
    return int(chunk_cfg.get("prose_target_max_tokens", chunk_cfg.get("max_tokens_per_chunk", 400)))


def _assert_chunk_integrity(chunks: list[Chunk], chunk_cfg: dict[str, Any]) -> bool:
    by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        by_doc[chunk.doc_id].append(chunk)
        if chunk.token_count > _max_allowed_tokens(chunk, chunk_cfg):
            return False
        if not chunk.section_path:
            return False
        if not chunk.chunk_type:
            return False

    for _, seq in by_doc.items():
        seq = sorted(seq, key=lambda c: c.chunk_index)
        for i, chunk in enumerate(seq):
            if chunk.chunk_index != i:
                return False
            if i == 0 and chunk.prev_chunk_id is not None:
                return False
            if i > 0 and chunk.prev_chunk_id != seq[i - 1].chunk_id:
                return False
            if i == len(seq) - 1 and chunk.next_chunk_id is not None:
                return False
            if i < len(seq) - 1 and chunk.next_chunk_id != seq[i + 1].chunk_id:
                return False
    return True


def _assert_tree_integrity(nodes: list[Node]) -> bool:
    if not nodes:
        return False
    node_map = {n.node_id: n for n in nodes}
    roots = [n for n in nodes if n.parent_id is None]
    if len(roots) != 1:
        return False
    for node in nodes:
        if node.parent_id is not None and node.parent_id not in node_map:
            return False
        if node.chunk_count < 0 or node.doc_count < 0:
            return False
        required = [
            node.node_id,
            node.children_ids,
            node.summary,
            node.keywords,
            node.centroid_vector,
            node.representative_chunk_ids,
        ]
        if any(x is None for x in required):
            return False
    return True


def _section_matches(chunk: Chunk, section_keywords: list[str]) -> bool:
    haystack = f"{chunk.major_section} {chunk.subsection}".lower()
    return any(key in haystack for key in section_keywords)


def _select_profile_chunks(chunks: list[Chunk], chunk_cfg: dict[str, Any]) -> tuple[list[Chunk], bool]:
    include_types = set(
        chunk_cfg.get(
            "profile_chunk_types",
            ["body_paragraph", "tables", "figures_captions", "code_pseudocode", "heading"],
        )
    )
    include_appendix = bool(chunk_cfg.get("include_appendix_in_profile", False))
    exclude_references = bool(chunk_cfg.get("exclude_references_from_profile", True))
    section_keywords = [str(x).lower() for x in chunk_cfg.get("profile_sections", []) if str(x).strip()]

    selected: list[Chunk] = []
    for chunk in chunks:
        if chunk.chunk_type not in include_types:
            continue
        if chunk.index_tier == "low_priority":
            continue
        if exclude_references and (chunk.is_reference or chunk.chunk_type == "references"):
            continue
        if not include_appendix and chunk.is_appendix:
            continue
        if section_keywords and not chunk.is_heading and not _section_matches(chunk, section_keywords):
            continue
        selected.append(chunk)

    if selected:
        return selected, False

    fallback = [
        c
        for c in chunks
        if not (c.is_reference or c.chunk_type == "references") and c.index_tier in {"primary", "secondary"}
    ]
    return fallback if fallback else chunks, True


def _slugify(value: str) -> str:
    lowered = value.strip().lower()
    lowered = re.sub(r"[^a-z0-9]+", "-", lowered)
    lowered = re.sub(r"-+", "-", lowered).strip("-")
    return lowered or "paper"


def _make_run_id(
    paper_slug: str,
    created_at: datetime,
    runs_dir: Path,
    seen_run_ids: set[str],
    source_path: str,
) -> str:
    stamp = created_at.strftime("%Y%m%d-%H%M%S")
    base = f"{stamp}--{paper_slug}"
    run_id = base
    if run_id in seen_run_ids or (runs_dir / run_id).exists():
        suffix = hashlib.sha1(f"{source_path}|{created_at.isoformat()}".encode("utf-8")).hexdigest()[:8]
        run_id = f"{base}-{suffix}"
    seen_run_ids.add(run_id)
    return run_id


def _make_summarizer(config: Config):
    backend = str(config.summarization.get("backend", "huggingface")).lower()
    model = config.summarization["model"]
    if backend == "huggingface":
        return HuggingFaceSummarizer(model=model)
    if backend == "openai":
        return OpenAISummarizer(model=model)
    raise ValueError(f"Unsupported summarization backend: {backend}")


def _normalize_source_path(path: str) -> str:
    try:
        return str(Path(path).resolve())
    except Exception:
        return path


def _latest_success_by_source(index_records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for record in index_records:
        if record.get("status") != "success":
            continue
        source = record.get("source_path")
        if not isinstance(source, str) or not source.strip():
            continue
        key = _normalize_source_path(source)
        prev = out.get(key)
        if prev is None:
            out[key] = record
            continue
        prev_created = str(prev.get("created_at", ""))
        cur_created = str(record.get("created_at", ""))
        if cur_created >= prev_created:
            out[key] = record
    return out


def _project_embeddings_2d(vectors: list[list[float]]) -> np.ndarray:
    if not vectors:
        return np.zeros((0, 2), dtype=float)

    arr = np.asarray(vectors, dtype=float)
    if arr.ndim != 2:
        arr = np.reshape(arr, (arr.shape[0], -1))
    if arr.shape[1] == 0:
        return np.zeros((arr.shape[0], 2), dtype=float)

    centered = arr - arr.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis_count = int(min(2, vh.shape[0]))
    if axis_count == 0:
        return np.zeros((arr.shape[0], 2), dtype=float)

    projected = centered @ vh[:axis_count].T
    if axis_count < 2:
        projected = np.pad(projected, ((0, 0), (0, 2 - axis_count)), mode="constant")
    return projected[:, :2]


def _project_embeddings_umap_2d(vectors: list[list[float]], umap_cfg: dict[str, Any]) -> np.ndarray:
    arr = np.asarray(vectors, dtype=float)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=float)
    if arr.ndim != 2:
        arr = np.reshape(arr, (arr.shape[0], -1))
    if arr.shape[0] < 3:
        return _project_embeddings_2d(vectors)

    try:
        from umap import UMAP

        n_neighbors = int(umap_cfg.get("n_neighbors", 15))
        n_neighbors = max(2, min(n_neighbors, arr.shape[0] - 1))
        umap_model = UMAP(
            n_neighbors=n_neighbors,
            n_components=2,
            min_dist=umap_cfg.get("min_dist", 0.0),
            metric=umap_cfg.get("metric", "cosine"),
            random_state=42,
        )
        projected = umap_model.fit_transform(arr)
        projected = np.asarray(projected, dtype=float)
        if projected.shape[1] < 2:
            projected = np.pad(projected, ((0, 0), (0, 2 - projected.shape[1])), mode="constant")
        return projected[:, :2]
    except Exception:
        return _project_embeddings_2d(vectors)


def _build_cluster_points(
    profile_chunks: list[Chunk],
    embeddings: list[list[float]],
    leaf_nodes: list[Node],
    clusters: list[list[int]],
    umap_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    projected = _project_embeddings_umap_2d(embeddings, umap_cfg=umap_cfg)
    points: list[dict[str, Any]] = []

    for cluster_index, (node, cluster_indices) in enumerate(zip(leaf_nodes, clusters, strict=True)):
        for chunk_idx in cluster_indices:
            if chunk_idx < 0 or chunk_idx >= len(profile_chunks):
                continue
            chunk = profile_chunks[chunk_idx]
            point = projected[chunk_idx]
            points.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "leaf_node_id": node.node_id,
                    "cluster_index": cluster_index,
                    "x": float(point[0]),
                    "y": float(point[1]),
                    "doc_id": chunk.doc_id,
                    "doc_title": chunk.doc_title,
                    "chunk_type": chunk.chunk_type,
                }
            )

    points.sort(key=lambda item: (str(item["leaf_node_id"]), str(item["chunk_id"])))
    return points


def _build_vector_clusters(
    profile_chunks: list[Chunk],
    embeddings: list[list[float]],
    topic_assignments: list[int],
    umap_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    projected = _project_embeddings_umap_2d(embeddings, umap_cfg=umap_cfg)
    points: list[dict[str, Any]] = []

    max_len = min(len(profile_chunks), len(topic_assignments), projected.shape[0])
    for idx in range(max_len):
        point = projected[idx]
        points.append(
            {
                "vector_id": f"vec_{idx:06d}",
                "topic_id": int(topic_assignments[idx]),
                "x": float(point[0]),
                "y": float(point[1]),
                "embedding_index": idx,
                "source_chunk_id": profile_chunks[idx].chunk_id,
            }
        )

    points.sort(key=lambda item: int(item["embedding_index"]))
    return points


def _run_single_doc_pipeline(
    doc: Document,
    config: Config,
    run_id: str,
    paper_slug: str,
    created_at: str,
    output_dir: Path,
) -> dict[str, Any]:
    timings: dict[str, float] = {}
    warnings: list[str] = []

    t0 = time.perf_counter()
    spans = parse_documents([doc])
    timings["parse"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    chunks = build_chunks(
        spans,
        max_tokens_per_chunk=int(config.chunking.get("max_tokens_per_chunk", 400)),
        tokenizer=config.chunking.get("tokenizer", "cl100k_base"),
        min_tokens_per_chunk=int(config.chunking.get("min_tokens_per_chunk", 40)),
        tiny_fragment_tokens=int(config.chunking.get("tiny_fragment_tokens", 35)),
        prose_overlap_tokens=int(config.chunking.get("prose_overlap_tokens", 20)),
        prose_target_min_tokens=int(config.chunking.get("prose_target_min_tokens", 120)),
        prose_target_max_tokens=int(config.chunking.get("prose_target_max_tokens", 220)),
        table_max_tokens=int(config.chunking.get("table_max_tokens", 450)),
        caption_max_tokens=int(config.chunking.get("caption_max_tokens", 140)),
        reference_max_tokens=int(config.chunking.get("reference_max_tokens", 160)),
        code_max_tokens=int(config.chunking.get("code_max_tokens", 260)),
        heading_max_tokens=int(config.chunking.get("heading_max_tokens", 80)),
    )
    timings["chunk"] = time.perf_counter() - t0

    if not chunks:
        raise ValueError("Chunking produced zero chunks.")

    chunk_type_distribution = dict(Counter(c.chunk_type for c in chunks))

    profile_chunks, profile_fallback_used = _select_profile_chunks(chunks, config.chunking)
    if profile_fallback_used:
        warnings.append("Profile section filter matched no chunks; fallback routing used.")
    if not profile_chunks:
        raise ValueError("No chunks selected for tree profile construction.")

    t0 = time.perf_counter()
    embedder = CachedEmbedder(
        SentenceTransformersEmbedder(config.embedding["model_name"]),
        cache_path=config.embedding["cache_path"],
    )
    embeddings = embedder.embed_texts([c.text for c in profile_chunks])
    timings["embed"] = time.perf_counter() - t0

    summarizer = _make_summarizer(config)

    t0 = time.perf_counter()
    leaf_result = build_leaf_nodes(profile_chunks, embeddings, config.bertopic, summarizer)
    timings["leaf_build"] = time.perf_counter() - t0

    node_doc_map: dict[str, set[str]] = {}
    chunk_by_id = {c.chunk_id: c for c in profile_chunks}
    child_text_map: dict[str, str] = {}
    for node in leaf_result.leaf_nodes:
        docs_for_node = {chunk_by_id[cid].doc_id for cid in node.children_ids if cid in chunk_by_id}
        node_doc_map[node.node_id] = docs_for_node
        text_parts = [chunk_by_id[cid].text for cid in node.children_ids if cid in chunk_by_id]
        child_text_map[node.node_id] = "\n".join(text_parts[:5])

    t0 = time.perf_counter()
    all_nodes, tree_stats = build_tree(
        leaf_result.leaf_nodes,
        child_text_map=child_text_map,
        node_doc_map=node_doc_map,
        cfg=config.bertopic,
        summarizer=summarizer,
    )
    timings["tree_build"] = time.perf_counter() - t0

    tree_levels = max(n.level for n in all_nodes) + 1
    root = next(n for n in all_nodes if n.parent_id is None)

    size_dist = Counter(str(n.chunk_count) for n in leaf_result.leaf_nodes)

    chunk_ok = _assert_chunk_integrity(chunks, config.chunking)
    tree_ok = _assert_tree_integrity(all_nodes)

    if not chunk_ok:
        warnings.append("Chunk integrity check failed.")
    if not tree_ok:
        warnings.append("Tree integrity check failed.")

    tree_profile = TreeProfile(
        root_node_id=root.node_id,
        levels=tree_levels,
        nodes=sorted(all_nodes, key=lambda n: (n.level, n.node_id)),
        stats={
            "document_count": 1,
            "chunk_count": len(chunks),
            "profile_chunk_count": len(profile_chunks),
            "leaf_count": len(leaf_result.leaf_nodes),
            "node_count": len(all_nodes),
            **tree_stats,
        },
    )

    profile_type_distribution = dict(Counter(c.chunk_type for c in profile_chunks))

    report = BuildReport(
        document_count=1,
        chunk_count=len(chunks),
        leaf_count=len(leaf_result.leaf_nodes),
        node_count=len(all_nodes),
        tree_levels=tree_levels,
        leaf_size_distribution=dict(size_dist),
        embedding_cache_hits=embedder.stats.hits,
        embedding_cache_misses=embedder.stats.misses,
        bertopic_stats={
            **leaf_result.stats,
            **tree_stats,
            "chunk_type_distribution": chunk_type_distribution,
            "profile_chunk_type_distribution": profile_type_distribution,
            "profile_chunk_count": len(profile_chunks),
            "profile_fallback_used": profile_fallback_used,
        },
        timings=timings,
        integrity_checks={"chunk_integrity": chunk_ok, "tree_integrity": tree_ok},
        run_id=run_id,
        paper_slug=paper_slug,
        source_path=doc.source_path,
        created_at=created_at,
        warnings=warnings,
    )

    export_chunks_jsonl(output_dir / config.output["chunks_file"], chunks)
    export_leaf_nodes(output_dir / config.output["leaf_nodes_file"], leaf_result.leaf_nodes)
    export_tree_profile(output_dir / config.output["tree_profile_file"], tree_profile)
    export_build_report(output_dir / config.output["build_report_file"], report)
    export_cluster_points(
        output_dir / config.output["cluster_points_file"],
        _build_cluster_points(
            profile_chunks,
            embeddings,
            leaf_result.leaf_nodes,
            leaf_result.clusters,
            umap_cfg=config.bertopic.get("umap", {}),
        ),
    )
    export_vector_clusters(
        output_dir / config.output["vector_clusters_file"],
        _build_vector_clusters(
            profile_chunks=profile_chunks,
            embeddings=embeddings,
            topic_assignments=leaf_result.topic_assignments,
            umap_cfg=config.bertopic.get("umap", {}),
        ),
    )

    chunk_type_pools: dict[str, list[str]] = defaultdict(list)
    for chunk in chunks:
        chunk_type_pools[chunk.chunk_type].append(chunk.chunk_id)

    return {
        "run_id": run_id,
        "paper_slug": paper_slug,
        "source_path": doc.source_path,
        "output_dir": str(output_dir),
        "status": "success",
        "created_at": created_at,
        "chunks": chunks,
        "profile_chunks": profile_chunks,
        "leaf_nodes": leaf_result.leaf_nodes,
        "nodes": all_nodes,
        "tree_profile": tree_profile,
        "report": report,
        "chunk_type_pools": dict(chunk_type_pools),
    }


def run_pipeline(config: Config) -> dict[str, Any]:
    mode = str(config.output.get("mode", "per_paper"))
    if mode != "per_paper":
        raise ValueError(f"Unsupported output.mode: {mode}. This build currently supports only 'per_paper'.")

    t0 = time.perf_counter()
    docs = ingest_documents(
        source_dir=config.input["source_dir"],
        glob_patterns=config.input["glob_patterns"],
        encoding=config.input.get("encoding", "utf-8"),
    )
    ingest_elapsed = time.perf_counter() - t0

    if not docs:
        raise ValueError("No input documents found.")

    runs_dir = Path(config.output.get("runs_dir", "out/runs"))
    index_path = runs_dir / "index.json"
    latest_pointer_path = Path(config.output.get("latest_pointer_file", "out/latest_run.json"))
    skip_existing = bool(config.output.get("skip_existing", True))
    existing_records = read_run_index(index_path)
    latest_success_map = _latest_success_by_source(existing_records)

    run_results: list[dict[str, Any]] = []
    successful_runs = 0
    failed_runs = 0
    skipped_runs = 0
    seen_run_ids: set[str] = set()

    for doc in docs:
        normalized_doc_source = _normalize_source_path(doc.source_path)
        if skip_existing and normalized_doc_source in latest_success_map:
            existing = latest_success_map[normalized_doc_source]
            skipped_runs += 1
            run_results.append(
                {
                    "run_id": existing.get("run_id"),
                    "paper_slug": existing.get("paper_slug"),
                    "source_path": doc.source_path,
                    "output_dir": existing.get("output_dir"),
                    "status": "skipped",
                    "reason": "already_generated",
                    "existing_run_id": existing.get("run_id"),
                    "created_at": existing.get("created_at"),
                }
            )
            continue

        created_dt = datetime.now(timezone.utc)
        created_at = created_dt.isoformat()
        paper_slug = _slugify(Path(doc.source_path).stem)
        run_id = _make_run_id(paper_slug, created_dt, runs_dir=runs_dir, seen_run_ids=seen_run_ids, source_path=doc.source_path)
        run_output_dir = runs_dir / run_id

        try:
            run_payload = _run_single_doc_pipeline(
                doc,
                config=config,
                run_id=run_id,
                paper_slug=paper_slug,
                created_at=created_at,
                output_dir=run_output_dir,
            )
            successful_runs += 1

            run_record = {
                "run_id": run_id,
                "paper_slug": paper_slug,
                "source_path": normalized_doc_source,
                "output_dir": str(run_output_dir),
                "created_at": created_at,
                "status": "success",
                "chunk_count": run_payload["report"].chunk_count,
                "leaf_count": run_payload["report"].leaf_count,
                "node_count": run_payload["report"].node_count,
                "tree_levels": run_payload["report"].tree_levels,
            }
            append_run_index(index_path, run_record)
            update_latest_pointer(latest_pointer_path, run_record)
            run_payload["run_record"] = run_record
            run_results.append(run_payload)
        except Exception as exc:
            failed_runs += 1
            failed_record = {
                "run_id": run_id,
                "paper_slug": paper_slug,
                "source_path": normalized_doc_source,
                "output_dir": str(run_output_dir),
                "created_at": created_at,
                "status": "failed",
                "error": str(exc),
            }
            append_run_index(index_path, failed_record)
            run_results.append(failed_record)

    summary = {
        "mode": mode,
        "ingest_seconds": ingest_elapsed,
        "documents_total": len(docs),
        "runs_total": len(run_results),
        "runs_succeeded": successful_runs,
        "runs_failed": failed_runs,
        "runs_skipped": skipped_runs,
        "attempted_runs": successful_runs + failed_runs,
        "skip_existing": skip_existing,
        "runs_dir": str(runs_dir),
        "index_file": str(index_path),
        "latest_pointer_file": str(latest_pointer_path),
    }

    if successful_runs == 0 and failed_runs > 0 and skipped_runs == 0:
        raise RuntimeError("All per-paper runs failed. Inspect out/runs/index.json for details.")

    return {
        "runs": run_results,
        "summary": summary,
    }
