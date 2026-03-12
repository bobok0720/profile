from __future__ import annotations

import json
from pathlib import Path

from kb_tree_profiler.config import load_config
from kb_tree_profiler.pipeline import run_pipeline


def test_end_to_end_outputs(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "paper_a.txt").write_text("Intro\n\nMethod section with key findings.", encoding="utf-8")
    (source_dir / "paper_b.txt").write_text("Abstract\n\nExperiments show stable behavior.", encoding="utf-8")

    out_dir = tmp_path / "out"
    runs_dir = out_dir / "runs"
    latest_file = out_dir / "latest_run.json"

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        """
input:
  source_dir: "{source}"
  glob_patterns: ["**/*.txt"]
output:
  dir: "{out}"
  runs_dir: "{runs}"
  latest_pointer_file: "{latest}"
""".format(
            source=source_dir.as_posix(),
            out=out_dir.as_posix(),
            runs=runs_dir.as_posix(),
            latest=latest_file.as_posix(),
        ),
        encoding="utf-8",
    )

    cfg = load_config(cfg_path)
    result = run_pipeline(cfg)

    success_runs = [run for run in result["runs"] if run.get("status") == "success"]
    assert len(success_runs) == 2

    run_ids = {run["run_id"] for run in success_runs}
    assert len(run_ids) == 2

    for run in success_runs:
        run_output = Path(run["output_dir"])
        chunks_file = run_output / "chunks.jsonl"
        leaf_file = run_output / "leaf_nodes.json"
        tree_file = run_output / "tree_profile.json"
        report_file = run_output / "build_report.json"
        vector_clusters_file = run_output / "vector_clusters.json"

        assert chunks_file.exists()
        assert leaf_file.exists()
        assert tree_file.exists()
        assert report_file.exists()
        assert vector_clusters_file.exists()

        first_chunk = json.loads(chunks_file.read_text(encoding="utf-8").splitlines()[0])
        assert "doc_id" in first_chunk
        assert "section_path" in first_chunk
        assert "chunk_index" in first_chunk
        assert "token_count" in first_chunk
        assert "prev_chunk_id" in first_chunk
        assert "next_chunk_id" in first_chunk
        assert "doc_title" in first_chunk
        assert "major_section" in first_chunk
        assert "subsection" in first_chunk
        assert "chunk_type" in first_chunk
        assert "is_appendix" in first_chunk
        assert "is_reference" in first_chunk
        assert "is_heading" in first_chunk

        tree = json.loads(tree_file.read_text(encoding="utf-8"))
        assert "root_node_id" in tree
        assert "nodes" in tree

        report = json.loads(report_file.read_text(encoding="utf-8"))
        for key in [
            "document_count",
            "chunk_count",
            "leaf_count",
            "node_count",
            "bertopic_stats",
            "leaf_size_distribution",
            "integrity_checks",
            "run_id",
            "paper_slug",
            "source_path",
            "created_at",
        ]:
            assert key in report

        vector_payload = json.loads(vector_clusters_file.read_text(encoding="utf-8"))
        assert isinstance(vector_payload, list)
        assert len(vector_payload) == int(report["bertopic_stats"]["profile_chunk_count"])
        first_vector = vector_payload[0]
        for key in ["vector_id", "topic_id", "x", "y", "embedding_index"]:
            assert key in first_vector

    index_file = runs_dir / "index.json"
    assert index_file.exists()
    index_payload = json.loads(index_file.read_text(encoding="utf-8"))
    assert isinstance(index_payload, list)
    success_records = [record for record in index_payload if record.get("status") == "success"]
    assert len(success_records) >= 2

    assert latest_file.exists()
    latest_payload = json.loads(latest_file.read_text(encoding="utf-8"))
    assert latest_payload.get("status") == "success"
    assert latest_payload.get("run_id") in run_ids
