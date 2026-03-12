from __future__ import annotations

import json
from pathlib import Path

from kb_tree_profiler.config import load_config
from kb_tree_profiler.pipeline import run_pipeline


def test_skip_existing_successful_runs(tmp_path: Path) -> None:
    source_dir = tmp_path / "docs"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "paper.txt").write_text("Abstract\n\nMethods and experiments.", encoding="utf-8")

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
  skip_existing: true
""".format(
            source=source_dir.as_posix(),
            out=out_dir.as_posix(),
            runs=runs_dir.as_posix(),
            latest=latest_file.as_posix(),
        ),
        encoding="utf-8",
    )

    cfg = load_config(cfg_path)
    first = run_pipeline(cfg)
    assert first["summary"]["runs_succeeded"] == 1
    assert first["summary"]["runs_skipped"] == 0

    second = run_pipeline(cfg)
    assert second["summary"]["runs_succeeded"] == 0
    assert second["summary"]["runs_failed"] == 0
    assert second["summary"]["runs_skipped"] == 1
    assert second["runs"][0]["status"] == "skipped"
    assert second["runs"][0]["reason"] == "already_generated"

    index_file = runs_dir / "index.json"
    records = json.loads(index_file.read_text(encoding="utf-8"))
    success_records = [r for r in records if r.get("status") == "success"]
    assert len(success_records) == 1
