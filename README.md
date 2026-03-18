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

## Local RAG QA API

Run local QA service (required for grounded answer panel in Tree Explorer):

```bash
export DASHSCOPE_API_KEY=your_key_here
# optional fallback if you prefer OPENAI_API_KEY naming:
# export OPENAI_API_KEY=$DASHSCOPE_API_KEY
kb-profile serve-qa --config configs/default.yaml
```

Current default QA model in config is `qwen3-omni-flash` via DashScope compatible endpoint.
The backend accepts either `DASHSCOPE_API_KEY` or `OPENAI_API_KEY`.

Health check:

```bash
curl http://127.0.0.1:8787/health
```

Example retrieval request:

```bash
curl -s http://127.0.0.1:8787/api/ask \
  -H "Content-Type: application/json" \
  -d '{
    "run_id": "20260311-083539--advanced-classical-mechanics",
    "query": "what is the Kaplan-Yorke relation",
    "top_k": 8
  }'
```

Optional request fields:
- `embedding_model`: override the primary retriever model for this request.

Voyage embedding backend:
- Set `embedding.backend: "voyage"` and `embedding.model_name` (for example `voyage-3-large`).
- Set `VOYAGE_API_KEY` in your environment (or `embedding.api_key` in config).
- Optional: set `embedding.api_base_url` if you are using a custom endpoint.
- Ready config preset: `configs/voyage.yaml`.
- For reduced Voyage limits, use throttling knobs:
  - `embedding.voyage_min_seconds_between_requests` (example `20`)
  - `embedding.voyage_max_retries` (example `30`)
  - `embedding.batch_size` (example `12`)

When frontend dev server is running, it proxies `/api/*` to `http://127.0.0.1:8787`.
