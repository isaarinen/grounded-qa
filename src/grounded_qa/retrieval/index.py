"""SQLite + FTS5 index store for chunks (Step 5)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from grounded_qa.ingest.chunk import Chunk

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    doc TEXT NOT NULL,
    section TEXT NOT NULL,
    text TEXT NOT NULL,
    sha256 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    id UNINDEXED,
    doc,
    section,
    text,
    tokenize = 'unicode61'
);

CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class BuildStats:
    """Summary of an index build/upsert run."""

    total: int
    added: int
    updated: int
    unchanged: int
    removed: int
    corpus_sha256: str


@dataclass(frozen=True)
class Bm25Hit:
    """A keyword-search hit from the FTS5 index."""

    id: str
    doc: str
    section: str
    text: str
    bm25: float


def compute_corpus_sha256(chunks: Iterable[Chunk]) -> str:
    """Stable fingerprint of the chunk set (sorted IDs + content hashes)."""
    hasher = hashlib.sha256()
    pairs = sorted((c.id, c.sha256) for c in chunks)
    hasher.update(json.dumps(pairs, ensure_ascii=False).encode("utf-8"))
    return hasher.hexdigest()


def connect(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection for reading or writing the index."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def build_index(chunks: Iterable[Chunk], db_path: Path) -> BuildStats:
    """Create or update the SQLite index transactionally (upsert-safe rebuilds).

    Existing rows with matching ``id`` are inserted or updated, rows no longer in
    the input are removed, and the FTS5 table is rebuilt from ``chunks`` inside
    the same transaction so keyword index and content can never drift apart.
    """
    chunk_list = list(chunks)
    ids = [c.id for c in chunk_list]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs in input; refusing to build index.")

    corpus_sha = compute_corpus_sha256(chunk_list)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = connect(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()

        existing = {
            row["id"]: row["sha256"] for row in conn.execute("SELECT id, sha256 FROM chunks")
        }

        added = 0
        updated = 0
        unchanged = 0
        for chunk in chunk_list:
            prev_sha = existing.get(chunk.id)
            if prev_sha is None:
                added += 1
            elif prev_sha != chunk.sha256:
                updated += 1
            else:
                unchanged += 1

        incoming_ids = set(ids)
        removed_ids = sorted(set(existing) - incoming_ids)

        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.executemany(
                """
                INSERT INTO chunks (id, doc, section, text, sha256)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    doc = excluded.doc,
                    section = excluded.section,
                    text = excluded.text,
                    sha256 = excluded.sha256
                """,
                [(c.id, c.doc, c.section, c.text, c.sha256) for c in chunk_list],
            )
            if removed_ids:
                conn.executemany("DELETE FROM chunks WHERE id = ?", [(rid,) for rid in removed_ids])

            # Rebuild FTS5 content in lockstep with the chunks table.
            conn.execute("DELETE FROM chunks_fts")
            conn.execute(
                """
                INSERT INTO chunks_fts (rowid, id, doc, section, text)
                SELECT rowid, id, doc, section, text FROM chunks
                """
            )

            meta = {
                "built_at": datetime.now(UTC).isoformat(),
                "corpus_sha256": corpus_sha,
                "chunk_count": str(len(chunk_list)),
            }
            conn.executemany(
                "INSERT INTO index_meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                list(meta.items()),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        return BuildStats(
            total=len(chunk_list),
            added=added,
            updated=updated,
            unchanged=unchanged,
            removed=len(removed_ids),
            corpus_sha256=corpus_sha,
        )
    finally:
        conn.close()


def get_index_stats(db_path: Path) -> dict[str, Any]:
    """Return chunk, document, and FTS counts plus build metadata."""
    if not db_path.is_file():
        raise FileNotFoundError(f"Index database does not exist: {db_path}")

    conn = connect(db_path)
    try:
        chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        fts_count = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
        doc_count = conn.execute("SELECT COUNT(DISTINCT doc) FROM chunks").fetchone()[0]
        meta = {
            row["key"]: row["value"] for row in conn.execute("SELECT key, value FROM index_meta")
        }
        top_docs = [
            {"doc": row["doc"], "chunks": row["n"]}
            for row in conn.execute(
                "SELECT doc, COUNT(*) AS n FROM chunks GROUP BY doc "
                "ORDER BY n DESC, doc ASC LIMIT 5"
            )
        ]
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"File is not a valid grounded-qa index: {db_path}") from exc
    finally:
        conn.close()

    return {
        "db_path": str(db_path),
        "db_size_bytes": db_path.stat().st_size,
        "chunk_count": chunk_count,
        "fts_count": fts_count,
        "fts_synced": chunk_count == fts_count,
        "document_count": doc_count,
        "corpus_sha256": meta.get("corpus_sha256", ""),
        "built_at": meta.get("built_at", ""),
        "top_documents": top_docs,
    }


def _to_fts_query(query: str) -> str:
    """Convert arbitrary user text into a safe AND-of-quoted-tokens FTS5 query."""
    words = query.replace('"', " ").split()
    return " ".join(f'"{w}"' for w in words if w.strip())


def search_bm25(db_path: Path, query: str, limit: int = 5) -> list[Bm25Hit]:
    """Run a basic BM25 keyword query against the index (full retriever in Step 7)."""
    if not db_path.is_file():
        raise FileNotFoundError(f"Index database does not exist: {db_path}")
    fts_query = _to_fts_query(query)
    if not fts_query or limit <= 0:
        return []

    conn = connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT c.id, c.doc, c.section, c.text, bm25(chunks_fts) AS score
            FROM chunks_fts
            JOIN chunks c ON c.rowid = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
            ORDER BY score ASC
            LIMIT ?
            """,
            (fts_query, limit),
        ).fetchall()
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"Failed to query index at {db_path}: {exc}") from exc
    finally:
        conn.close()

    return [
        Bm25Hit(
            id=row["id"],
            doc=row["doc"],
            section=row["section"],
            text=row["text"],
            bm25=float(row["score"]),
        )
        for row in rows
    ]


def read_chunks_jsonl(path: Path) -> list[Chunk]:
    """Load chunks from a JSONL file."""
    chunks: list[Chunk] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                chunks.append(Chunk(**json.loads(line)))
    return chunks
