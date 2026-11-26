"""Configurable chunking and hybrid (BM25 + TF-IDF) retrieval engine."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from forgeai.ingestion.loader import LoadedDocument
from forgeai.models import RetrievalConfig


@dataclass
class TextChunk:
    chunk_id: str
    filename: str
    unit_label: str
    text: str


@dataclass
class RetrievedChunk:
    chunk: TextChunk
    score: float
    bm25_score: float
    tfidf_score: float


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_.-]+", text.lower())


def _chunk_text_block(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if not text.strip():
        return []
    if len(text) <= chunk_size:
        return [text.strip()]

    overlap = min(chunk_overlap, max(0, chunk_size - 50))
    step = max(50, chunk_size - overlap)

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            # Prefer snapping to paragraph, newline, or sentence boundary near the end
            window = text[start:end]
            snap_candidates = [
                window.rfind("\n\n"),
                window.rfind("\n"),
                window.rfind(". "),
                window.rfind("; "),
                window.rfind(" "),
            ]
            for pos in snap_candidates:
                if pos >= int(len(window) * 0.55):
                    end = start + pos + 1
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(start + 1, end - overlap)
        if step <= 0:
            break
    return chunks


def chunk_documents(docs: Iterable[LoadedDocument], config: RetrievalConfig) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for doc in docs:
        if doc.file_type == "csv":
            # Keep CSV header context in every row-group chunk so tabular lookup + RAG both work cleanly
            header_line = f"CSV File: {doc.filename} | Columns: {', '.join(doc.headers)}"
            batch: list[str] = []
            batch_len = len(header_line)
            batch_start_row = 1
            for idx, unit in enumerate(doc.units, start=1):
                line = f"Row {idx}: {unit['text']}"
                if batch and batch_len + len(line) + 1 > config.chunk_size:
                    text = header_line + "\n" + "\n".join(batch)
                    chunks.append(
                        TextChunk(
                            chunk_id=f"{doc.filename}::rows_{batch_start_row}-{idx - 1}",
                            filename=doc.filename,
                            unit_label=f"rows {batch_start_row}-{idx - 1}",
                            text=text,
                        )
                    )
                    # Keep 1-row overlap for boundary continuity
                    overlap_rows = batch[-1:] if config.chunk_overlap > 0 else []
                    batch = overlap_rows + [line]
                    batch_len = len(header_line) + sum(len(r) + 1 for r in batch)
                    batch_start_row = max(1, idx - len(overlap_rows))
                else:
                    batch.append(line)
                    batch_len += len(line) + 1
            if batch:
                end_row = len(doc.units)
                text = header_line + "\n" + "\n".join(batch)
                chunks.append(
                    TextChunk(
                        chunk_id=f"{doc.filename}::rows_{batch_start_row}-{end_row}",
                        filename=doc.filename,
                        unit_label=f"rows {batch_start_row}-{end_row}",
                        text=text,
                    )
                )
        else:
            for u_idx, unit in enumerate(doc.units, start=1):
                sub_chunks = _chunk_text_block(
                    unit["text"],
                    chunk_size=config.chunk_size,
                    chunk_overlap=config.chunk_overlap,
                )
                for s_idx, sub in enumerate(sub_chunks, start=1):
                    label = unit.get("unit_label", f"unit {u_idx}")
                    chunks.append(
                        TextChunk(
                            chunk_id=f"{doc.filename}::{label}::c{s_idx}",
                            filename=doc.filename,
                            unit_label=label,
                            text=sub,
                        )
                    )
    return chunks


class HybridRetriever:
    """Fast, zero-external-API hybrid retriever combining BM25 + char/word TF-IDF."""

    def __init__(self, docs: list[LoadedDocument], config: RetrievalConfig) -> None:
        self.docs = docs
        self.config = config
        self.chunks = chunk_documents(docs, config)
        self._tokenized_corpus = [_tokenize(c.text) for c in self.chunks]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self.chunks else None

        if self.chunks:
            self._vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                lowercase=True,
                sublinear_tf=True,
                min_df=1,
            )
            self._tfidf_matrix = self._vectorizer.fit_transform([c.text for c in self.chunks])
        else:
            self._vectorizer = None
            self._tfidf_matrix = None

    def retrieve(self, query: str, top_k: int | None = None, min_score: float | None = None) -> list[RetrievedChunk]:
        if not self.chunks or not query.strip():
            return []

        k = top_k if top_k is not None else self.config.top_k
        threshold = min_score if min_score is not None else self.config.min_score_threshold
        q_tokens = _tokenize(query)

        # BM25 scores normalized to [0, 1] via max-norm (preserving absolute signal if max > 0)
        if self._bm25 is not None and q_tokens:
            raw_bm25 = np.array(self._bm25.get_scores(q_tokens), dtype=float)
            max_bm25 = float(np.max(raw_bm25)) if raw_bm25.size else 0.0
            norm_bm25 = raw_bm25 / max_bm25 if max_bm25 > 0 else np.zeros_like(raw_bm25)
        else:
            norm_bm25 = np.zeros(len(self.chunks), dtype=float)

        # TF-IDF cosine similarity is naturally in [0, 1]
        if self._vectorizer is not None and self._tfidf_matrix is not None:
            q_vec = self._vectorizer.transform([query])
            raw_tfidf = cosine_similarity(q_vec, self._tfidf_matrix).flatten()
        else:
            raw_tfidf = np.zeros(len(self.chunks), dtype=float)

        mode = self.config.retrieval_mode
        if mode == "bm25":
            combined = norm_bm25
        elif mode == "tfidf":
            combined = raw_tfidf
        else:
            w_b = self.config.bm25_weight
            w_t = self.config.tfidf_weight
            total_w = max(1e-9, w_b + w_t)
            combined = (w_b * norm_bm25 + w_t * raw_tfidf) / total_w

        # Require at least minimal lexical/semantic signal when threshold > 0
        order = np.argsort(-combined)
        results: list[RetrievedChunk] = []
        for idx in order:
            score = float(combined[idx])
            raw_t = float(raw_tfidf[idx])
            raw_b = float(norm_bm25[idx])
            # Guard against pure zero-overlap noise when BM25 max is tiny or query has no hits
            if raw_t < 0.02 and raw_b < 0.05:
                continue
            if score < threshold:
                continue
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[int(idx)],
                    score=round(score, 4),
                    bm25_score=round(raw_b, 4),
                    tfidf_score=round(raw_t, 4),
                )
            )
            if len(results) >= k:
                break
        return results
