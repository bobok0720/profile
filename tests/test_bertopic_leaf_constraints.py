from __future__ import annotations

from kb_tree_profiler.leaf_builder import build_leaf_nodes
from kb_tree_profiler.schemas import Chunk
from kb_tree_profiler.summarizer import OpenAISummarizer


def _mk_chunk(i: int) -> Chunk:
    return Chunk(
        chunk_id=f"c{i}",
        doc_id=f"d{i % 3}",
        doc_source_path=f"/tmp/doc_{i % 3}.txt",
        section_path=["S"],
        chunk_index=i,
        text=f"topic text {i} about retrieval pipelines and embeddings",
        token_count=10,
        prev_chunk_id=f"c{i-1}" if i else None,
        next_chunk_id=f"c{i+1}" if i < 29 else None,
    )


def test_leaf_size_constraints_normal_corpus() -> None:
    chunks = [_mk_chunk(i) for i in range(30)]
    vectors = [[float((i + j) % 11) for j in range(16)] for i in range(30)]
    cfg = {
        "leaf_target_min": 5,
        "leaf_target_max": 12,
        "min_topic_size": 5,
        "nr_topics": "auto",
        "umap": {},
        "hdbscan": {},
    }
    res = build_leaf_nodes(chunks, vectors, cfg, OpenAISummarizer("gpt-4o-mini"))
    sizes = [n.chunk_count for n in res.leaf_nodes]
    assert all(5 <= s <= 12 for s in sizes)


def test_leaf_small_corpus_fallback() -> None:
    chunks = [_mk_chunk(i) for i in range(3)]
    vectors = [[float((i + j) % 7) for j in range(12)] for i in range(3)]
    cfg = {
        "leaf_target_min": 5,
        "leaf_target_max": 12,
        "min_topic_size": 5,
        "nr_topics": "auto",
        "umap": {},
        "hdbscan": {},
    }
    res = build_leaf_nodes(chunks, vectors, cfg, OpenAISummarizer("gpt-4o-mini"))
    assert sum(n.chunk_count for n in res.leaf_nodes) == 3


def test_leaf_build_preserves_raw_topic_assignments(monkeypatch) -> None:
    chunks = [_mk_chunk(i) for i in range(3)]
    vectors = [[float((i + j) % 7) for j in range(12)] for i in range(3)]
    cfg = {
        "leaf_target_min": 1,
        "leaf_target_max": 12,
        "min_topic_size": 2,
        "nr_topics": "auto",
        "umap": {},
        "hdbscan": {},
    }

    def fake_topics(*_args, **_kwargs):
        return [4, -1, 4]

    monkeypatch.setattr("kb_tree_profiler.leaf_builder._run_bertopic", fake_topics)
    res = build_leaf_nodes(chunks, vectors, cfg, OpenAISummarizer("gpt-4o-mini"))
    assert res.topic_assignments == [4, -1, 4]
