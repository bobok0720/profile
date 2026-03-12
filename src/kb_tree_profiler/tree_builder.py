from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from .leaf_builder import _merge_undersized, _run_bertopic, _split_oversized
from .schemas import Node
from .summarizer import SummarizerBackend


def _node_id(level: int, children_ids: list[str]) -> str:
    payload = f"{level}|{'|'.join(sorted(children_ids))}".encode("utf-8")
    return f"node_{hashlib.sha1(payload).hexdigest()[:14]}"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12))


def build_tree(
    leaf_nodes: list[Node],
    child_text_map: dict[str, str],
    node_doc_map: dict[str, set[str]],
    cfg: dict[str, Any],
    summarizer: SummarizerBackend,
) -> tuple[list[Node], dict[str, Any]]:
    if not leaf_nodes:
        return [], {"recursive_levels": 0, "parent_topic_runs": 0}

    all_nodes = list(leaf_nodes)
    current = leaf_nodes
    level = 1
    parent_topic_runs = 0

    while len(current) > 1:
        texts = [child_text_map.get(n.node_id, n.summary) for n in current]
        vectors = np.array([n.centroid_vector for n in current], dtype=float)
        topics = _run_bertopic(
            texts,
            vectors,
            min_topic_size=max(2, cfg.get("min_topic_size", 5)),
            nr_topics=cfg.get("nr_topics", "auto"),
            umap_cfg=cfg.get("umap", {}),
            hdbscan_cfg=cfg.get("hdbscan", {}),
        )
        parent_topic_runs += 1

        groups: dict[int, list[int]] = {}
        for idx, topic in enumerate(topics):
            groups.setdefault(topic, []).append(idx)
        clusters = list(groups.values())
        clusters = _split_oversized(clusters, max_size=cfg.get("leaf_target_max", 12))
        clusters = _merge_undersized(clusters, vectors, min_size=2)

        next_level: list[Node] = []
        for cluster in clusters:
            children = [current[i] for i in cluster]
            children_ids = [c.node_id for c in children]
            centroid = vectors[cluster].mean(axis=0)
            cohesion = float(np.mean([_cos(vectors[i], centroid) for i in cluster]))

            chunk_count = sum(c.chunk_count for c in children)
            doc_ids: set[str] = set()
            for child in children:
                doc_ids.update(node_doc_map.get(child.node_id, set()))
            rep_ids: list[str] = []
            for child in children:
                rep_ids.extend(child.representative_chunk_ids)
            rep_ids = rep_ids[:5]

            text_pool = [child_text_map.get(c.node_id, c.summary) for c in children]
            parent = Node(
                node_id=_node_id(level, children_ids),
                level=level,
                parent_id=None,
                children_ids=children_ids,
                summary=summarizer.summarize(text_pool, max_words=80),
                keywords=summarizer.keywords(text_pool, top_k=8),
                centroid_vector=centroid.astype(float).tolist(),
                representative_chunk_ids=rep_ids,
                chunk_count=chunk_count,
                doc_count=len(doc_ids),
                cohesion_score=cohesion,
            )
            for child in children:
                child.parent_id = parent.node_id
            next_level.append(parent)
            child_text_map[parent.node_id] = parent.summary
            node_doc_map[parent.node_id] = doc_ids

        all_nodes.extend(next_level)
        current = next_level
        level += 1

    stats = {"recursive_levels": level - 1, "parent_topic_runs": parent_topic_runs}
    return all_nodes, stats
