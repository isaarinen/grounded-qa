"""BM25 keyword retriever backed by SQLite FTS5."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path

from grounded_qa.config import get_settings
from grounded_qa.retrieval.base import RetrievedChunk, Retriever
from grounded_qa.retrieval.index import connect

TOKEN_RE = re.compile(r"\w+", re.UNICODE)

# Column order in chunks_fts: (id UNINDEXED, doc, section, text).
BM25_COLUMN_WEIGHTS = (0.0, 1.5, 3.0, 1.0)


def build_fts_or_query(query: str, max_terms: int = 64) -> str:
    """Build a safe FTS5 OR-query of quoted word tokens from natural-language input.

    OR semantics let BM25 score partial matches while naturally ranking chunks
    that match more query terms first; quoting each token prevents FTS5 syntax
    errors from user punctuation or keywords like AND/OR/NOT.
    """
    seen: set[str] = set()
    terms: list[str] = []
    for tok in TOKEN_RE.findall(query.lower()):
        if tok not in seen:
            seen.add(tok)
            terms.append(f'"{tok}"')
            if len(terms) >= max_terms:
                break
    return " OR ".join(terms)


class BM25Retriever(Retriever):
    """Keyword retriever returning ranked chunks with positive BM25 scores."""

    def __init__(self, db_path: Path, *, top_k: int | None = None) -> None:
        self.db_path = Path(db_path)
        self.default_top_k = top_k

    def _resolve_limit(self, top_k: int | None) -> int:
        if top_k is not None:
            return top_k
        if self.default_top_k is not None:
            return self.default_top_k
        return get_settings().retrieval_top_k

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        limit = self._resolve_limit(top_k)
        if limit <= 0 or not query.strip():
            return []
        if not self.db_path.is_file():
            raise FileNotFoundError(f"Index database does not exist: {self.db_path}")

        fts_query = build_fts_or_query(query)
        if not fts_query:
            return []

        weights_sql = ", ".join(str(w) for w in BM25_COLUMN_WEIGHTS)
        with closing(connect(self.db_path)) as conn:
            try:
                rows = conn.execute(
                    f"""
                    SELECT c.id, c.doc, c.section, c.text, c.sha256,
                           bm25(chunks_fts, {weights_sql}) AS raw_bm25
                    FROM chunks_fts
                    JOIN chunks c ON c.rowid = chunks_fts.rowid
                    WHERE chunks_fts MATCH ?
                    ORDER BY raw_bm25 ASC, c.id ASC
                    LIMIT ?
                    """,
                    (fts_query, limit),
                ).fetchall()
            except sqlite3.DatabaseError as exc:
                raise ValueError(f"Failed BM25 query on {self.db_path}: {exc}") from exc

        return [
            RetrievedChunk(
                id=row["id"],
                doc=row["doc"],
                section=row["section"],
                text=row["text"],
                sha256=row["sha256"],
                score=-float(row["raw_bm25"]),
            )
            for row in rows
        ]
