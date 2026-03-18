from __future__ import annotations

import argparse
import json

from .config import load_config
from .pipeline import run_pipeline
from .qa_service import run_qa_server


def main() -> None:
    parser = argparse.ArgumentParser(prog="kb-profile")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="Build the knowledge-base tree profile")
    build.add_argument("--config", required=True, help="Path to YAML config")

    serve_qa = sub.add_parser("serve-qa", help="Run local QA API server")
    serve_qa.add_argument("--config", required=True, help="Path to YAML config")

    args = parser.parse_args()

    if args.command == "build":
        cfg = load_config(args.config)
        result = run_pipeline(cfg)

        run_summaries = [
            {
                "run_id": run.get("run_id"),
                "paper_slug": run.get("paper_slug"),
                "source_path": run.get("source_path"),
                "output_dir": run.get("output_dir"),
                "run_type": (
                    getattr(run.get("report"), "run_type", None)
                    if run.get("status") == "success"
                    else run.get("run_type")
                ),
                "status": run.get("status"),
                "embedding_model": (
                    getattr(run.get("report"), "embedding_model", None)
                    if run.get("status") == "success"
                    else run.get("embedding_model")
                ),
                "document_count": run.get("report").document_count if run.get("status") == "success" else run.get("document_count"),
                "chunk_count": run.get("report").chunk_count if run.get("status") == "success" else None,
                "node_count": run.get("report").node_count if run.get("status") == "success" else None,
                "existing_run_id": run.get("existing_run_id"),
                "reason": run.get("reason"),
                "error": run.get("error"),
            }
            for run in result.get("runs", [])
        ]

        print(
            json.dumps(
                {
                    "summary": result.get("summary", {}),
                    "runs": run_summaries,
                },
                indent=2,
            )
        )
    elif args.command == "serve-qa":
        run_qa_server(args.config)


if __name__ == "__main__":
    main()
