from __future__ import annotations

import hashlib
from pathlib import Path

from .schemas import Document


def stable_doc_id(path: Path, root: Path) -> str:
    rel = path.relative_to(root).as_posix()
    digest = hashlib.sha1(rel.encode("utf-8")).hexdigest()[:12]
    return f"doc_{digest}"


def ingest_documents(source_dir: str, glob_patterns: list[str], encoding: str = "utf-8") -> list[Document]:
    root = Path(source_dir).resolve()
    files: list[Path] = []
    for pattern in glob_patterns:
        files.extend(root.glob(pattern))

    docs: list[Document] = []
    for path in sorted({p for p in files if p.is_file()}):
        suffix = path.suffix.lower()
        text = ""
        if suffix in {".md", ".txt"}:
            text = path.read_text(encoding=encoding)
        docs.append(
            Document(
                doc_id=stable_doc_id(path, root),
                source_path=str(path),
                text=text,
                metadata={"suffix": suffix},
            )
        )
    return docs
