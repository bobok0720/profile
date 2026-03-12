# KB Tree Profiler

Build a tree-structured knowledge profile from Markdown/TXT/PDF docs using Docling + BERTopic.

## Quickstart

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e .[dev]
kb-profile build --config configs/default.yaml
pytest
```

## Outputs

- Per-paper runs are written to `out/runs/<timestamp--paper-slug>/`:
  - `chunks.jsonl`
  - `leaf_nodes.json`
  - `tree_profile.json`
  - `build_report.json`
  - `cluster_points.json` (exact embedded chunks projected to 2D with leaf-cluster assignment)
  - `vector_clusters.json` (raw embedding vectors with BERTopic topic IDs and UMAP-2D coordinates)
- Shared run metadata:
  - `out/runs/index.json`
  - `out/latest_run.json`
- Re-run behavior:
  - By default, already-generated source files are skipped (`output.skip_existing: true`).
  - Set `output.skip_existing: false` if you want to force regeneration.

## Notes

- PDF parsing is handled via `docling`. Ensure it is installed and importable in your environment.
- Default summarization uses a free Hugging Face model (`Qwen/Qwen2.5-1.5B-Instruct`).
- Optional: set `HF_TOKEN` (or `HUGGINGFACEHUB_API_TOKEN`) for better rate limits on Hugging Face Inference API.

## Frontend Visualization

After generating outputs in `out/`, run:

```bash
cd frontend
npm install
npm run dev
```

Then open [http://localhost:5173](http://localhost:5173).

Dedicated exact-cluster page:
- [http://localhost:5173/clusters.html](http://localhost:5173/clusters.html)
  - This page reads `vector_clusters.json`.
  - If a run shows “This run predates vector clustering export; regenerate this run.”, rebuild that run with current code.

Notes:
- Preferred: frontend auto-discovers runs from `out/runs/index.json` when reachable.
- For Vite dev mode, easiest workflow is to copy run artifacts into `frontend/public/data/runs`:
  - `cp -R out/runs frontend/public/data/`
  - Then refresh the app and choose a run from the top-right selector.
- Legacy fallback still works with `frontend/public/data/tree_profile.json` and `chunks.jsonl`.
