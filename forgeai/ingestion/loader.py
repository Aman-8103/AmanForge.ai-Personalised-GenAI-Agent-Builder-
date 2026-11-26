"""Document loader and inventory builder for ForgeAI."""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from forgeai.models import DocumentSummary


SUPPORTED_EXTENSIONS = {".pdf", ".csv", ".txt", ".md", ".markdown", ".json"}


@dataclass
class LoadedDocument:
    filename: str
    filepath: str
    file_type: str
    size_bytes: int
    full_text: str
    units: list[dict[str, Any]] = field(default_factory=list)  # pages for PDF, row groups for CSV, sections for TXT/MD
    headers: list[str] = field(default_factory=list)
    num_units: int = 0


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_keywords(text: str, limit: int = 10) -> list[str]:
    stopwords = {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
        "will", "shall", "have", "has", "not", "but", "all", "any", "can", "may",
        "must", "policy", "page", "document", "section", "staff", "company", "per",
        "within", "upon", "into", "over", "under", "more", "than", "other", "such",
    }
    words = re.findall(r"\b[a-zA-Z][a-zA-Z0-9_-]{3,}\b", text.lower())
    counts: dict[str, int] = {}
    for w in words:
        if w not in stopwords:
            counts[w] = counts.get(w, 0) + 1
    ranked = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    return [w for w, _ in ranked[:limit]]


def load_single_document(path: Path) -> LoadedDocument:
    ext = path.suffix.lower()
    size_bytes = path.stat().st_size
    filename = path.name

    if ext == ".pdf":
        reader = PdfReader(str(path))
        units: list[dict[str, Any]] = []
        pages_text: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = _clean_text(raw)
            if cleaned:
                units.append({"unit_label": f"page {idx}", "text": cleaned})
                pages_text.append(f"[Page {idx}]\n{cleaned}")
        full_text = "\n\n".join(pages_text)
        return LoadedDocument(
            filename=filename,
            filepath=str(path),
            file_type="pdf",
            size_bytes=size_bytes,
            full_text=full_text,
            units=units,
            num_units=len(reader.pages),
        )

    if ext == ".csv":
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            headers = list(reader.fieldnames or [])
            rows = list(reader)
        units = []
        lines = []
        for idx, row in enumerate(rows, start=1):
            row_str = " | ".join(f"{k}: {v}" for k, v in row.items() if v is not None)
            units.append({"unit_label": f"row {idx}", "text": row_str, "row": row})
            lines.append(f"Row {idx}: {row_str}")
        full_text = f"CSV Columns: {', '.join(headers)}\n" + "\n".join(lines)
        return LoadedDocument(
            filename=filename,
            filepath=str(path),
            file_type="csv",
            size_bytes=size_bytes,
            full_text=full_text,
            units=units,
            headers=headers,
            num_units=len(rows),
        )

    if ext == ".json":
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        try:
            parsed = json.loads(raw_text)
            pretty = json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            pretty = raw_text
        cleaned = _clean_text(pretty)
        lines = cleaned.splitlines()
        return LoadedDocument(
            filename=filename,
            filepath=str(path),
            file_type="json",
            size_bytes=size_bytes,
            full_text=cleaned,
            units=[{"unit_label": "json", "text": cleaned}],
            num_units=len(lines),
        )

    # .txt, .md, .markdown
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    cleaned = _clean_text(raw_text)
    lines = cleaned.splitlines()
    return LoadedDocument(
        filename=filename,
        filepath=str(path),
        file_type=ext.lstrip("."),
        size_bytes=size_bytes,
        full_text=cleaned,
        units=[{"unit_label": "text", "text": cleaned}],
        num_units=len(lines),
    )


def load_documents_from_dir(docs_dir: str | os.PathLike[str]) -> list[LoadedDocument]:
    root = Path(docs_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Document directory does not exist: {docs_dir}")

    docs: list[LoadedDocument] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS and not path.name.startswith("."):
            docs.append(load_single_document(path))
    return docs


def summarize_documents(docs: list[LoadedDocument], preview_chars: int = 1200) -> list[DocumentSummary]:
    summaries: list[DocumentSummary] = []
    for doc in docs:
        preview = doc.full_text[:preview_chars]
        if len(doc.full_text) > preview_chars:
            preview += "\n...[truncated]"
        summaries.append(
            DocumentSummary(
                filename=doc.filename,
                file_type=doc.file_type,
                size_bytes=doc.size_bytes,
                num_units=doc.num_units,
                headers=doc.headers,
                preview=preview,
                key_topics=_extract_keywords(doc.full_text),
            )
        )
    return summaries
