"""Tests for the SQLite + FTS5 index store (step 5)."""

import json
import sqlite3
from pathlib import Path

import pytest
from typer.testing import CliRunner

from grounded_qa.cli import app as cli_app
from grounded_qa.ingest.chunk import Chunk
from grounded_qa.retrieval.index import (
    build_index,
    get_index_stats,
    search_bm25,
)


def make_chunk(cid: str, doc: str, text: str, section: str = "intro") -> Chunk:
    import hashlib

    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return Chunk(id=cid, doc=doc, section=section, text=text, sha256=digest)


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    return [
        make_chunk(
            "tutorial/security#oauth2#0",
            "tutorial/security",
            "OAuth2 password flow with security scopes and dependency injection in FastAPI.",
            section="oauth2",
        ),
        make_chunk(
            "tutorial/path-params#intro#0",
            "tutorial/path-params",
            "Declare path parameters with Python type annotations. FastAPI validates types.",
            section="path-parameters",
        ),
        make_chunk(
            "advanced/testing#client#0",
            "advanced/testing",
            "Use TestClient to run tests against your FastAPI application with pytest.",
            section="test-client",
        ),
    ]


def test_build_creates_schema_and_fts_rows(sample_chunks: list[Chunk], tmp_path: Path) -> None:
    db = tmp_path / "nested" / "index.sqlite"
    stats = build_index(sample_chunks, db)

    assert stats.total == 3
    assert (stats.added, stats.updated, stats.unchanged, stats.removed) == (3, 0, 0, 0)

    info = get_index_stats(db)
    assert info["chunk_count"] == 3
    assert info["fts_count"] == 3
    assert info["fts_synced"] is True
    assert info["document_count"] == 3
    assert info["corpus_sha256"] == stats.corpus_sha256
    assert info["db_size_bytes"] > 0
    assert len(info["top_documents"]) == 3


def test_upsert_safe_rebuild_and_incremental_updates(
    sample_chunks: list[Chunk], tmp_path: Path
) -> None:
    db = tmp_path / "index.sqlite"
    build_index(sample_chunks, db)

    # Identical rebuild: all unchanged, no duplicates, FTS synced.
    second = build_index(sample_chunks, db)
    assert (second.added, second.updated, second.unchanged, second.removed) == (0, 0, 3, 0)
    assert second.corpus_sha256 == get_index_stats(db)["corpus_sha256"]
    assert get_index_stats(db)["chunk_count"] == 3

    # Modify one chunk text in place (same ID), remove another.
    modified = [
        sample_chunks[0],
        sample_chunks[1],
        make_chunk(
            "advanced/testing#client#0",
            "advanced/testing",
            "httpx ASGITransport async client testing guide zebraunicorn.",
            section="async-tests",
        ),
    ]
    third = build_index(modified, db)
    assert (third.added, third.updated, third.unchanged, third.removed) == (0, 1, 2, 0)
    assert third.corpus_sha256 != second.corpus_sha256
    assert get_index_stats(db)["chunk_count"] == 3

    assert len(search_bm25(db, "zebraunicorn")) == 1
    assert search_bm25(db, "pytest") == []  # old text no longer in FTS

    # Drop a chunk from input: removed from chunks and FTS.
    fourth = build_index(modified[:2], db)
    assert fourth.removed == 1
    assert fourth.total == 2
    assert search_bm25(db, "zebraunicorn") == []
    assert get_index_stats(db)["fts_count"] == 2


def test_duplicate_ids_rejected_without_corrupting_existing_db(
    sample_chunks: list[Chunk], tmp_path: Path
) -> None:
    db = tmp_path / "index.sqlite"
    build_index(sample_chunks, db)
    before = get_index_stats(db)["corpus_sha256"]

    dup = [*sample_chunks, make_chunk(sample_chunks[0].id, "x", "other text")]
    with pytest.raises(ValueError, match="Duplicate chunk IDs"):
        build_index(dup, db)

    assert get_index_stats(db)["corpus_sha256"] == before
    assert get_index_stats(db)["chunk_count"] == 3


def test_bm25_ranking_and_unsafe_query_syntax(sample_chunks: list[Chunk], tmp_path: Path) -> None:
    db = tmp_path / "index.sqlite"
    build_index(sample_chunks, db)

    hits = search_bm25(db, "OAuth2 security")
    assert hits and hits[0].id == "tutorial/security#oauth2#0"
    assert hits[0].bm25 < 0

    # Special FTS5 punctuation / operators must not raise OperationalError.
    for nasty in ['"unclosed quote', "@app.get('/items/{id}')", "NEAR/5 OR -", "* : ^ (", "___"]:
        search_bm25(db, nasty)

    assert search_bm25(db, "   ") == []
    assert search_bm25(db, "OAuth2", limit=0) == []
    assert len(search_bm25(db, "FastAPI", limit=1)) == 1


def test_missing_or_invalid_db_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        get_index_stats(tmp_path / "missing.sqlite")
    with pytest.raises(FileNotFoundError):
        search_bm25(tmp_path / "missing.sqlite", "query")

    bad_file = tmp_path / "not_a_db.sqlite"
    bad_file.write_bytes(b"this is definitely not sqlite" * 10)
    with pytest.raises(ValueError):
        get_index_stats(bad_file)


def test_cli_index_build_stats_and_search(sample_chunks: list[Chunk], tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as fh:
        for chunk in sample_chunks:
            fh.write(
                json.dumps(
                    {
                        "id": chunk.id,
                        "doc": chunk.doc,
                        "section": chunk.section,
                        "text": chunk.text,
                        "sha256": chunk.sha256,
                    }
                )
                + "\n"
            )
    db = tmp_path / "index.sqlite"
    runner = CliRunner()

    r1 = runner.invoke(cli_app, ["index", "build", "--chunks", str(chunks_path), "--db", str(db)])
    assert r1.exit_code == 0, r1.output
    assert "Indexed 3 chunks" in r1.stdout
    assert "Added: 3" in r1.stdout

    r2 = runner.invoke(cli_app, ["index", "build", "--chunks", str(chunks_path), "--db", str(db)])
    assert r2.exit_code == 0, r2.output
    assert "Added: 0, updated: 0, unchanged: 3, removed: 0" in r2.stdout

    s = runner.invoke(cli_app, ["index", "stats", "--db", str(db)])
    assert s.exit_code == 0, s.output
    assert "Documents: 3" in s.stdout
    assert "Chunks: 3" in s.stdout
    assert "(synced: True)" in s.stdout

    q = runner.invoke(cli_app, ["index", "search", "OAuth2 security", "--db", str(db)])
    assert q.exit_code == 0, q.output
    assert "tutorial/security#oauth2#0" in q.stdout

    missing = runner.invoke(cli_app, ["index", "stats", "--db", str(tmp_path / "missing.db")])
    assert missing.exit_code == 1
    assert "Failed to read index stats" in missing.output


def test_empty_build_creates_valid_zero_index(tmp_path: Path) -> None:
    db = tmp_path / "empty.sqlite"
    stats = build_index([], db)
    assert stats.total == 0
    info = get_index_stats(db)
    assert info["chunk_count"] == 0 and info["fts_synced"] is True
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM index_meta").fetchone()[0] >= 3
