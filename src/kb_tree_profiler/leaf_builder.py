from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from .schemas import Chunk, Node
from .summarizer import SummarizerBackend


@dataclass(slots=True)
class LeafBuildResult:
    leaf_nodes: list[Node]
    clusters: list[list[int]]
    topic_assignments: list[int]
    stats: dict[str, Any]


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))


def _run_bertopic(
    texts: list[str],
    vectors: np.ndarray,
    min_topic_size: int,
    nr_topics: str | int,
    umap_cfg: dict[str, Any],
    hdbscan_cfg: dict[str, Any],
) -> list[int]:
    try:
        from bertopic import BERTopic
        from hdbscan import HDBSCAN
        from umap import UMAP

        umap_model = UMAP(
            n_neighbors=umap_cfg.get("n_neighbors", 15),
            n_components=umap_cfg.get("n_components", 10),
            min_dist=umap_cfg.get("min_dist", 0.0),
            metric=umap_cfg.get("metric", "cosine"),
            random_state=42,
        )
        hdbscan_model = HDBSCAN(
            min_cluster_size=hdbscan_cfg.get("min_cluster_size", min_topic_size),
            metric=hdbscan_cfg.get("metric", "euclidean"),
            cluster_selection_method=hdbscan_cfg.get("cluster_selection_method", "eom"),
            prediction_data=True,
        )
        model = BERTopic(
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            min_topic_size=min_topic_size,
            nr_topics=nr_topics,
            calculate_probabilities=False,
            verbose=False,
        )
        topics, _ = model.fit_transform(texts, embeddings=vectors)
        return [int(t) for t in topics]
    except Exception:
        # Fallback deterministic groups
        size = max(1, min_topic_size)
        return [i // size for i in range(len(texts))]


def _initial_clusters(topics: list[int]) -> list[list[int]]:
    groups: dict[int, list[int]] = {}
    for idx, topic in enumerate(topics):
        groups.setdefault(topic, []).append(idx)
    outliers = groups.pop(-1, [])
    clusters = list(groups.values())
    for idx in outliers:
        clusters.append([idx])
    return [sorted(c) for c in clusters if c]


def _split_oversized(clusters: list[list[int]], max_size: int) -> list[list[int]]:
    balanced: list[list[int]] = []
    for cluster in clusters:
        if len(cluster) <= max_size:
            balanced.append(cluster)
            continue
        for i in range(0, len(cluster), max_size):
            balanced.append(cluster[i : i + max_size])
    return balanced


def _merge_undersized(
    clusters: list[list[int]],
    vectors: np.ndarray,
    min_size: int,
    max_size: int | None = None,
) -> list[list[int]]:
    if len(clusters) <= 1:
        return clusters

    clusters = [list(c) for c in clusters]
    changed = True
    while changed:
        changed = False
        for i, cluster in enumerate(list(clusters)):
            if len(cluster) >= min_size:
                continue
            if len(clusters) == 1:
                return clusters
            c_vec = vectors[cluster].mean(axis=0)
            best_j = None
            best_sim = -2.0
            for j, other in enumerate(clusters):
                if i == j:
                    continue
                if max_size is not None and (len(other) + len(cluster)) > max_size:
                    continue
                o_vec = vectors[other].mean(axis=0)
                sim = _cos(c_vec, o_vec)
                if sim > best_sim:
                    best_sim = sim
                    best_j = j
            if best_j is None and max_size is not None:
                # If no merge candidate fits the max bound, fall back to nearest cluster.
                for j, other in enumerate(clusters):
                    if i == j:
                        continue
                    o_vec = vectors[other].mean(axis=0)
                    sim = _cos(c_vec, o_vec)
                    if sim > best_sim:
                        best_sim = sim
                        best_j = j
            if best_j is not None:
                clusters[best_j].extend(cluster)
                clusters[best_j].sort()
                clusters.pop(i)
                changed = True
                break
    return clusters


def _cluster_centroid(indices: list[int], vectors: np.ndarray) -> np.ndarray:
    return vectors[indices].mean(axis=0)


def _representative_chunks(indices: list[int], vectors: np.ndarray, chunk_ids: list[str], top_k: int = 3) -> list[str]:
    centroid = _cluster_centroid(indices, vectors)
    scored: list[tuple[float, str]] = []
    for idx in indices:
        scored.append((_cos(vectors[idx], centroid), chunk_ids[idx]))
    scored.sort(reverse=True)
    return [cid for _, cid in scored[:top_k]]


def _node_id(level: int, children_ids: list[str]) -> str:
    payload = f"{level}|{'|'.join(sorted(children_ids))}".encode("utf-8")
    return f"node_{hashlib.sha1(payload).hexdigest()[:14]}"


def build_leaf_nodes(
    chunks: list[Chunk],
    vectors: list[list[float]],
    cfg: dict[str, Any],
    summarizer: SummarizerBackend,
    level: int = 0,
) -> LeafBuildResult:
    if not chunks:
        return LeafBuildResult([], [], [], {"topics": 0, "outliers": 0, "split_ops": 0, "merge_ops": 0})

    arr = np.array(vectors, dtype=float)
    topics = _run_bertopic(
        [c.text for c in chunks],
        arr,
        min_topic_size=cfg.get("min_topic_size", 5),
        nr_topics=cfg.get("nr_topics", "auto"),
        umap_cfg=cfg.get("umap", {}),
        hdbscan_cfg=cfg.get("hdbscan", {}),
    )
    clusters = _initial_clusters(topics)
    pre_split = len(clusters)
    clusters = _split_oversized(clusters, max_size=cfg.get("leaf_target_max", 12))
    split_ops = max(0, len(clusters) - pre_split)
    pre_merge = len(clusters)
    min_size = cfg.get("leaf_target_min", 5)
    max_size = cfg.get("leaf_target_max", 12)
    clusters = _merge_undersized(clusters, arr, min_size=min_size, max_size=max_size)
    clusters = _split_oversized(clusters, max_size=max_size)
    clusters = _merge_undersized(clusters, arr, min_size=min_size, max_size=max_size)
    merge_ops = max(0, pre_merge - len(clusters))

    nodes: list[Node] = []
    chunk_ids = [c.chunk_id for c in chunks]
    for cluster in clusters:
        cluster_chunks = [chunks[i] for i in cluster]
        child_ids = [c.chunk_id for c in cluster_chunks]
        centroid = _cluster_centroid(cluster, arr)
        cohesion = float(np.mean([_cos(arr[i], centroid) for i in cluster]))
        texts = [c.text for c in cluster_chunks]
        docs = {c.doc_id for c in cluster_chunks}
        summary = summarizer.summarize(texts, max_words=80)
        keywords = summarizer.keywords(texts, top_k=8)
        nodes.append(
            Node(
                node_id=_node_id(level, child_ids),
                level=level,
                parent_id=None,
                children_ids=child_ids,
                summary=summary,
                keywords=keywords,
                centroid_vector=centroid.astype(float).tolist(),
                representative_chunk_ids=_representative_chunks(cluster, arr, chunk_ids),
                chunk_count=len(cluster_chunks),
                doc_count=len(docs),
                cohesion_score=cohesion,
            )
        )

    stats = {
        "topics": len(set(topics)),
        "outliers": topics.count(-1),
        "split_ops": split_ops,
        "merge_ops": merge_ops,
    }
    return LeafBuildResult(nodes, clusters, topics, stats)
