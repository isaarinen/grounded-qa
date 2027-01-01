"""Tests for the bge embedding indexer (step 6) — offline via fake embedders."""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from grounded_qa.cli import app as cli_app
from grounded_qa.ingest.chunk import Chunk
from grounded_qa.retrieval import embeddings as emb_module
from grounded_qa.retrieval.embeddings import (
    LazyEmbeddingStore,
    build_embeddings,
    load_embeddings,
)


class HashFakeEmbedder:
    """Deterministic offline embedder producing fixed-dim vectors from SHA-256."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.batches: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.batches.append(list(texts))
        rows = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            repeated = (digest * ((self.dim // len(digest)) + 1))[: self.dim]
            rows.append([b + 1.0 for b in repeated])
        return np.asarray(rows, dtype=np.float32)


def make_chunks(count: int = 3) -> list[Chunk]:
    chunks = []
    for i in range(count):
        text = f"FastAPI chunk number {i} about topic_{i}"
        chunks.append(
            Chunk(
                id=f"doc#sec#{i}",
                doc="doc",
                section="sec",
                text=text,
                sha256=hashlib.sha256(text.encode()).hexdigest(),
            )
        )
    return chunks


def test_build_and_load_embeddings(tmp_path: Path) -> None:
    out = tmp_path / "sub" / "embeddings.npz"
    fake = HashFakeEmbedder(dim=12)
    chunks = make_chunks(4)

    result = build_embeddings(chunks, out, model_name="test-model", batch_size=3, embedder=fake)
    assert result.skipped is False
    assert result.embedded_count == 4
    assert result.total_chunks == 4
    assert result.dim == 12
    assert [len(b) for b in fake.batches] == [3, 1]

    art = load_embeddings(out)
    assert art.vectors.shape == (4, 12)
    assert art.chunk_ids == [c.id for c in chunks]
    assert art.model_name == "test-model"
    assert art.corpus_sha256 == result.corpus_sha256
    # Vectors are L2-normalized.
    np.testing.assert_allclose(np.linalg.norm(art.vectors, axis=1), np.ones(4), atol=1e-5)
    assert not list(out.parent.glob("*.tmp"))


def test_cache_hit_skips_and_never_instantiates_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "embeddings.npz"
    chunks = make_chunks(3)
    build_embeddings(chunks, out, embedder=HashFakeEmbedder())

    def forbidden_ctor(*args: object, **kwargs: object) -> object:
        raise AssertionError("FastEmbedder must not be constructed on a cache hit")

    monkeypatch.setattr(emb_module, "FastEmbedder", forbidden_ctor)
    result = build_embeddings(chunks, out, model_name="BAAI/bge-small-en-v1.5")
    assert result.skipped is True
    assert result.embedded_count == 0
    assert result.total_chunks == 3


def test_reembeds_only_on_corpus_or_model_change(tmp_path: Path) -> None:
    out = tmp_path / "embeddings.npz"
    chunks = make_chunks(3)
    first_fake = HashFakeEmbedder()
    r1 = build_embeddings(chunks, out, model_name="m1", embedder=first_fake)
    assert r1.embedded_count == 3

    second_fake = HashFakeEmbedder()
    r2 = build_embeddings(chunks, out, model_name="m1", embedder=second_fake)
    assert r2.skipped is True and second_fake.batches == []

    # Corpus content changes -> re-embeds.
    changed = make_chunks(3)
    changed[0] = Chunk(
        id=changed[0].id,
        doc=changed[0].doc,
        section=changed[0].section,
        text="Updated FastAPI text",
        sha256=hashlib.sha256(b"Updated FastAPI text").hexdigest(),
    )
    change_fake = HashFakeEmbedder()
    r3 = build_embeddings(changed, out, model_name="m1", embedder=change_fake)
    assert r3.skipped is False and r3.embedded_count == 3 and len(change_fake.batches) > 0
    assert r3.corpus_sha256 != r1.corpus_sha256

    # Model changes -> re-embeds.
    model_fake = HashFakeEmbedder()
    r4 = build_embeddings(changed, out, model_name="m2", embedder=model_fake)
    assert r4.skipped is False and r4.model_name == "m2"


def test_lazy_embedding_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "embeddings.npz"
    build_embeddings(make_chunks(5), out, model_name="lazy-m", embedder=HashFakeEmbedder(dim=8))

    calls = 0
    original_load = emb_module.load_embeddings

    def counting_load(path: Path) -> object:
        nonlocal calls
        calls += 1
        return original_load(path)

    monkeypatch.setattr(emb_module, "load_embeddings", counting_load)
    store = LazyEmbeddingStore(out)
    assert store.loaded is False
    assert calls == 0  # nothing read from disk yet

    vectors = store.vectors
    assert vectors.shape == (5, 8)
    assert store.loaded is True and calls == 1
    assert len(store) == 5 and store.dim == 8 and store.model_name == "lazy-m"
    assert store.chunk_ids[0] == "doc#sec#0" and calls == 1  # cached after first load

    missing = LazyEmbeddingStore(tmp_path / "missing.npz")
    assert missing.loaded is False
    with pytest.raises(FileNotFoundError):
        _ = missing.vectors


def test_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        build_embeddings([], tmp_path / "x.npz", embedder=HashFakeEmbedder())
    with pytest.raises(ValueError):
        build_embeddings(
            make_chunks(1), tmp_path / "x.npz", batch_size=0, embedder=HashFakeEmbedder()
        )

    dup = [make_chunks(1)[0], make_chunks(1)[0]]
    with pytest.raises(ValueError):
        build_embeddings(dup, tmp_path / "x.npz", embedder=HashFakeEmbedder())

    bad_npz = tmp_path / "bad.npz"
    np.savez(
        bad_npz, vectors=np.zeros((2, 4), dtype=np.float32), chunk_ids=np.array(["a", "b", "c"])
    )
    with pytest.raises(ValueError):
        load_embeddings(bad_npz)

    missing_npz = tmp_path / "missing.npz"
    with pytest.raises(FileNotFoundError):
        load_embeddings(missing_npz)


def test_cli_embed_build_and_stats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as fh:
        for c in make_chunks(3):
            fh.write(
                json.dumps(
                    {
                        "id": c.id,
                        "doc": c.doc,
                        "section": c.section,
                        "text": c.text,
                        "sha256": c.sha256,
                    }
                )
                + "\n"
            )
    out = tmp_path / "embeddings.npz"

    created: list[HashFakeEmbedder] = []

    class FakeFactory(HashFakeEmbedder):
        def __init__(self, model_name: str = "test", cache_dir: object = None) -> None:
            super().__init__(dim=8)
            self.model_name = model_name
            created.append(self)

    monkeypatch.setattr(emb_module, "FastEmbedder", FakeFactory)
    runner = CliRunner()

    r1 = runner.invoke(
        cli_app, ["embed", "build", "--chunks", str(chunks_path), "--output", str(out)]
    )
    assert r1.exit_code == 0, r1.output
    assert "Embedded 3 chunks" in r1.stdout
    assert len(created) == 1

    r2 = runner.invoke(
        cli_app, ["embed", "build", "--chunks", str(chunks_path), "--output", str(out)]
    )
    assert r2.exit_code == 0, r2.output
    assert "Already up to date (skipped embedding): 3 vectors" in r2.stdout
    assert len(created) == 1  # model not constructed again

    s = runner.invoke(
        cli_app,
        ["embed", "stats", "--embeddings", str(out), "--chunks", str(chunks_path)],
    )
    assert s.exit_code == 0, s.output
    assert "Loaded on startup: False" in s.stdout
    assert "Shape: (3, 8)" in s.stdout
    assert "Current chunks fingerprint match: True" in s.stdout

    missing = runner.invoke(cli_app, ["embed", "stats", "--embeddings", str(tmp_path / "none.npz")])
    assert missing.exit_code == 1
