"""Tests for document ingestion and hybrid BM25 + TF-IDF retrieval."""

from pathlib import Path
from scripts.generate_demo_docs import build_demo1_docs, build_demo2_docs
from forgeai.ingestion.loader import load_documents_from_dir, summarize_documents
from forgeai.ingestion.retriever import HybridRetriever
from forgeai.models import RetrievalConfig


def test_load_and_retrieve_hr_pdfs(tmp_path: Path) -> None:
    demo_dir = tmp_path / "hr"
    build_demo1_docs(demo_dir)
    docs = load_documents_from_dir(demo_dir / "docs")
    assert len(docs) == 3
    summaries = summarize_documents(docs)
    assert all(s.file_type == "pdf" for s in summaries)

    retriever = HybridRetriever(docs, RetrievalConfig(chunk_size=550, chunk_overlap=100, top_k=4))
    hits = retriever.retrieve("How many days of annual leave for 5 years of service?")
    assert hits
    assert hits[0].chunk.filename == "leave_and_attendance_policy.pdf"
    assert "22 working days" in hits[0].chunk.text


def test_load_and_retrieve_csv_and_pdfs(tmp_path: Path) -> None:
    demo_dir = tmp_path / "spares"
    build_demo2_docs(demo_dir)
    docs = load_documents_from_dir(demo_dir / "docs")
    assert len(docs) == 3
    csv_docs = [d for d in docs if d.file_type == "csv"]
    assert len(csv_docs) == 1
    assert "part_id" in csv_docs[0].headers

    retriever = HybridRetriever(docs, RetrievalConfig(chunk_size=600, chunk_overlap=80, top_k=5))
    hits = retriever.retrieve("SP-102 Turbocharger Nozzle Ring lead time and price")
    assert any(h.chunk.filename == "spares_catalogue.csv" and "SP-102" in h.chunk.text for h in hits)
