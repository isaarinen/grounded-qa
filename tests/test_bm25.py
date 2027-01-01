"""Unit tests for the FTS5 BM25 retriever (step 7)."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from grounded_qa.cli import app as cli_app
from grounded_qa.ingest.chunk import Chunk
from grounded_qa.retrieval.base import Retriever
from grounded_qa.retrieval.bm25 import BM25Retriever, build_fts_or_query
from grounded_qa.retrieval.index import build_index


def make_chunk(cid: str, doc: str, section: str, text: str) -> Chunk:
    import hashlib

    return Chunk(
        id=cid,
        doc=doc,
        section=section,
        text=text,
        sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    db = tmp_path / "bm25.sqlite"
    chunks = [
        make_chunk(
            "doc-dep#1#0",
            "tutorial/dependencies",
            "dependency-injection",
            "Dependency injection in FastAPI uses Depends. With Depends you can "
            "declare dependencies for path operations and inject services.",
        ),
        make_chunk(
            "doc-mention#1#0",
            "tutorial/background",
            "background-tasks",
            "You can run background tasks and mention Depends briefly in a note.",
        ),
        make_chunk(
            "doc-sec#1#0",
            "tutorial/security",
            "oauth2-scopes",
            "Security scopes and OAuth2 tokens protect endpoints. " * 3,
        ),
        make_chunk(
            "doc-body#1#0",
            "tutorial/other",
            "other-topic",
            "A passing mention of oauth2-scopes inside prose without the rest of the topic.",
        ),
        make_chunk(
            "doc-tie-a#1#0",
            "tutorial/tie",
            "tie",
            "Identical zebra body for deterministic ordering test.",
        ),
        make_chunk(
            "doc-tie-b#1#0",
            "tutorial/tie",
            "tie",
            "Identical zebra body for deterministic ordering test.",
        ),
    ]
    build_index(chunks, db)
    return db


def test_retriever_protocol_and_ranked_scores(db_path: Path) -> None:
    retriever = BM25Retriever(db_path, top_k=3)
    assert isinstance(retriever, Retriever)

    hits = retriever.retrieve("Depends dependency injection")
    assert 1 <= len(hits) <= 3
    assert hits[0].id == "doc-dep#1#0"
    assert hits[0].score > 0
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert hits[0].sha256 and len(hits[0].sha256) == 64
    assert "Depends" in hits[0].text
    assert hits[0].doc == "tutorial/dependencies"


def test_bm25_score_ordering_between_relevance_levels(db_path: Path) -> None:
    hits = BM25Retriever(db_path).retrieve("Depends dependency injection", top_k=5)
    ids = [h.id for h in hits]
    # Full coverage of terms ranks ahead of a doc that mentions "Depends" once.
    assert ids.index("doc-dep#1#0") < ids.index("doc-mention#1#0")


def test_section_weight_boosts_heading_matches(db_path: Path) -> None:
    hits = BM25Retriever(db_path).retrieve("oauth2 scopes", top_k=5)
    ids = [h.id for h in hits]
    # Section heading match ("oauth2-scopes") beats a passing body mention.
    assert ids.index("doc-sec#1#0") < ids.index("doc-body#1#0")


def test_partial_match_or_semantics(db_path: Path) -> None:
    # Nonsense term alongside "OAuth2" still finds OAuth2 docs (pure AND would be empty).
    hits = BM25Retriever(db_path).retrieve("OAuth2 qzxwvnodoesnotexist", top_k=5)
    assert any(h.id == "doc-sec#1#0" for h in hits)


def test_top_k_precedence_and_defaults(db_path: Path) -> None:
    r = BM25Retriever(db_path, top_k=1)
    assert len(r.retrieve("FastAPI Depends oauth2 zebra")) == 1
    assert len(r.retrieve("FastAPI Depends oauth2 zebra", top_k=3)) == 3
    assert r.retrieve("zebra", top_k=0) == []
    # Unconfigured default falls back to settings (5).
    assert len(BM25Retriever(db_path).retrieve("FastAPI Depends oauth2 zebra")) == 5


def test_deterministic_tie_breaking(db_path: Path) -> None:
    r = BM25Retriever(db_path)
    first = [h.id for h in r.retrieve("zebra")]
    second = [h.id for h in r.retrieve("zebra")]
    assert first == second
    assert first.index("doc-tie-a#1#0") < first.index("doc-tie-b#1#0")


def test_special_characters_and_missing_db(db_path: Path, tmp_path: Path) -> None:
    r = BM25Retriever(db_path)
    assert r.retrieve("   ") == []
    assert r.retrieve("!!! ??? ###") == []
    # FTS5 keywords and syntax characters never cause OperationalError.
    assert isinstance(r.retrieve('AND OR NOT NEAR "unclosed (parenthesis [bracket]'), list)
    assert isinstance(r.retrieve('@app.get("/items/{item_id}")'), list)

    with pytest.raises(FileNotFoundError):
        BM25Retriever(tmp_path / "nonexistent.sqlite").retrieve("test")

    # Connections are closed cleanly: another writer can rebuild right after retrieval.
    build_index([], db_path)


def test_build_fts_or_query_escaping() -> None:
    assert build_fts_or_query("hello world") == '"hello" OR "world"'
    assert build_fts_or_query('"unbalanced AND -dash') == '"unbalanced" OR "and" OR "dash"'
    assert build_fts_or_query("!!!") == ""


def test_cli_retrieve_command(db_path: Path) -> None:
    runner = CliRunner()
    ok = runner.invoke(
        cli_app, ["retrieve", "Depends dependency injection", "--db", str(db_path), "-k", "2"]
    )
    assert ok.exit_code == 0, ok.output
    assert "doc-dep#1#0" in ok.stdout
    assert "score=" in ok.stdout

    none = runner.invoke(cli_app, ["retrieve", "qzxwvnodoesnotexist", "--db", str(db_path)])
    assert none.exit_code == 0
    assert "No matching chunks." in none.stdout

    missing = runner.invoke(cli_app, ["retrieve", "test", "--db", str(db_path.parent / "none.db")])
    assert missing.exit_code == 1
    assert "Retrieval failed" in missing.output
