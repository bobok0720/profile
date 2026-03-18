from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class Config:
    input: dict[str, Any]
    docling: dict[str, Any]
    chunking: dict[str, Any]
    embedding: dict[str, Any]
    bertopic: dict[str, Any]
    summarization: dict[str, Any]
    qa: dict[str, Any]
    output: dict[str, Any]
    runtime: dict[str, Any] = field(default_factory=dict)


DEFAULT_CONFIG = {
    "input": {
        "source_dir": "tests/fixtures/docs",
        "glob_patterns": ["**/*.md", "**/*.txt", "**/*.pdf"],
        "encoding": "utf-8",
    },
    "docling": {
        "enable_ocr": False,
        "prefer_structure": True,
    },
    "chunking": {
        "tokenizer": "cl100k_base",
        "max_tokens_per_chunk": 400,
        "min_tokens_per_chunk": 40,
        "overlap_tokens": 0,
        "tiny_fragment_tokens": 35,
        "prose_overlap_tokens": 20,
        "prose_target_min_tokens": 120,
        "prose_target_max_tokens": 220,
        "table_max_tokens": 450,
        "caption_max_tokens": 140,
        "reference_max_tokens": 160,
        "code_max_tokens": 260,
        "heading_max_tokens": 80,
        "exclude_references_from_profile": True,
        "include_appendix_in_profile": False,
        "profile_chunk_types": ["body_paragraph", "tables", "figures_captions", "code_pseudocode", "heading"],
        "profile_sections": [
            "abstract",
            "intro",
            "introduction",
            "method",
            "methods",
            "experiment",
            "experiments",
            "results",
            "conclusion",
        ],
    },
    "embedding": {
        "backend": "sentence_transformers",
        "model_name": "BAAI/bge-large-en-v1.5",
        "batch_size": 16,
        "cache_path": ".cache/embeddings.sqlite",
        "api_key": "",
        "api_base_url": "https://api.voyageai.com/v1/embeddings",
        "input_type": "",
        "request_timeout_seconds": 120,
        "voyage_max_retries": 8,
        "voyage_min_seconds_between_requests": 0,
        "voyage_retry_backoff_seconds": 2,
        "voyage_max_retry_backoff_seconds": 60,
        "e5_mistral_query_instruction": "Given a user question, retrieve passages that answer it.",
    },
    "bertopic": {
        "leaf_target_min": 5,
        "leaf_target_max": 12,
        "min_topic_size": 5,
        "nr_topics": "auto",
        "umap": {"n_neighbors": 15, "n_components": 10, "min_dist": 0.0, "metric": "cosine"},
        "hdbscan": {"min_cluster_size": 5, "metric": "euclidean", "cluster_selection_method": "eom"},
    },
    "summarization": {
        "backend": "huggingface",
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "max_summary_words": 80,
        "keyword_top_k": 8,
    },
    "qa": {
        "enabled": True,
        "api_host": "127.0.0.1",
        "api_port": 8787,
        "top_k": 8,
        "max_context_chunks": 8,
        "max_chunk_chars": 900,
        "openai_model": "qwen3-omni-flash",
        "api_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "answer_max_output_tokens": 700,
        "request_timeout_seconds": 60,
    },
    "output": {
        "dir": "out",
        "runs_dir": "out/runs",
        "mode": "per_paper",
        "skip_existing": True,
        "corpus": {
            "enabled": False,
            "slug": "",
            "label": "",
        },
        "latest_pointer_file": "out/latest_run.json",
        "chunks_file": "chunks.jsonl",
        "leaf_nodes_file": "leaf_nodes.json",
        "tree_profile_file": "tree_profile.json",
        "build_report_file": "build_report.json",
        "cluster_points_file": "cluster_points.json",
        "vector_clusters_file": "vector_clusters.json",
    },
    "runtime": {"random_seed": 42, "log_level": "INFO"},
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> Config:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    merged = deep_merge(DEFAULT_CONFIG, data)
    return Config(**merged)
