"""Dense embeddings for chunks with disk persistence and corpus-change caching."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from grounded_qa.ingest.chunk import Chunk
from grounded_qa.retrieval.index import compute_corpus_sha256

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    """Minimal text embedder interface (implemented by fastembed or test fakes)."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return a (len(texts), dim) float32 array of embeddings."""
        ...


class FastEmbedder:
    """Lazy wrapper around ``fastembed.TextEmbedding`` for bge models."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, cache_dir: Path | None = None) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model: object | None = None

    def _ensure_model(self) -> object:
        if self._model is None:
            from fastembed import TextEmbedding

            kwargs: dict[str, object] = {"model_name": self.model_name}
            if self.cache_dir is not None:
                kwargs["cache_dir"] = str(self.cache_dir)
            self._model = TextEmbedding(**kwargs)  # type: ignore[arg-type]
        return self._model

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        model = self._ensure_model()
        vectors = np.asarray(list(model.embed(list(texts))), dtype=np.float32)  # type: ignore[attr-defined]
        return normalize_vectors(vectors)


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows so inner product equals cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


@dataclass(frozen=True)
class EmbeddingArtifact:
    """In-memory view of a persisted embedding matrix."""

    vectors: np.ndarray
    chunk_ids: list[str]
    model_name: str
    corpus_sha256: str

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])

    def __len__(self) -> int:
        return len(self.chunk_ids)


@dataclass(frozen=True)
class EmbeddingBuildResult:
    """Outcome of an embedding build run."""

    output_path: Path
    total_chunks: int
    embedded_count: int
    dim: int
    model_name: str
    corpus_sha256: str
    skipped: bool


def load_embeddings(path: Path) -> EmbeddingArtifact:
    """Read an ``.npz`` embedding artifact from disk into memory."""
    if not path.is_file():
        raise FileNotFoundError(f"Embeddings file does not exist: {path}")

    try:
        with np.load(path, allow_pickle=False) as data:
            vectors = np.asarray(data["vectors"], dtype=np.float32)
            chunk_ids = [str(x) for x in data["chunk_ids"].tolist()]
            model_name = str(data["model_name"])
            corpus_sha256 = str(data["corpus_sha256"])
    except (KeyError, ValueError, OSError) as exc:
        raise ValueError(f"Invalid embeddings artifact at {path}: {exc}") from exc

    if vectors.ndim != 2 or vectors.shape[0] != len(chunk_ids):
        raise ValueError(
            f"Mismatched vectors shape {vectors.shape} and chunk_ids count {len(chunk_ids)}."
        )

    return EmbeddingArtifact(
        vectors=vectors,
        chunk_ids=chunk_ids,
        model_name=model_name,
        corpus_sha256=corpus_sha256,
    )


class LazyEmbeddingStore:
    """Hold a path to embeddings on disk and only load the matrix on first access."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._artifact: EmbeddingArtifact | None = None

    @property
    def loaded(self) -> bool:
        return self._artifact is not None

    def _get(self) -> EmbeddingArtifact:
        if self._artifact is None:
            self._artifact = load_embeddings(self.path)
        return self._artifact

    @property
    def vectors(self) -> np.ndarray:
        return self._get().vectors

    @property
    def chunk_ids(self) -> list[str]:
        return self._get().chunk_ids

    @property
    def dim(self) -> int:
        return self._get().dim

    @property
    def model_name(self) -> str:
        return self._get().model_name

    @property
    def corpus_sha256(self) -> str:
        return self._get().corpus_sha256

    def __len__(self) -> int:
        return len(self._get())


def _save_embeddings_atomic(
    path: Path,
    vectors: np.ndarray,
    chunk_ids: list[str],
    model_name: str,
    corpus_sha256: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        with tmp_path.open("wb") as fh:
            np.savez_compressed(
                fh,
                vectors=vectors.astype(np.float32),
                chunk_ids=np.asarray(chunk_ids, dtype=np.str_),
                model_name=np.str_(model_name),
                corpus_sha256=np.str_(corpus_sha256),
            )
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _is_cache_current(
    existing: EmbeddingArtifact | None,
    chunk_ids: list[str],
    model_name: str,
    corpus_sha256: str,
) -> bool:
    if existing is None:
        return False
    return (
        existing.corpus_sha256 == corpus_sha256
        and existing.model_name == model_name
        and existing.chunk_ids == chunk_ids
        and existing.vectors.shape[0] == len(chunk_ids)
    )


def build_embeddings(
    chunks: Sequence[Chunk],
    output_path: Path,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = 64,
    embedder: Embedder | None = None,
) -> EmbeddingBuildResult:
    """Embed all chunks to ``output_path``, skipping if corpus and model are unchanged.

    ``embedder`` is only constructed via :class:`FastEmbedder` on demand when an
    actual embedding pass is required (so cache hits never load the model).
    """
    if not chunks:
        raise ValueError("Cannot build embeddings from an empty chunk list.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    chunk_ids = [c.id for c in chunks]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Duplicate chunk IDs supplied to build_embeddings.")

    corpus_sha = compute_corpus_sha256(chunks)

    if output_path.is_file():
        existing = load_embeddings(output_path)
        if _is_cache_current(existing, chunk_ids, model_name, corpus_sha):
            return EmbeddingBuildResult(
                output_path=output_path,
                total_chunks=len(existing),
                embedded_count=0,
                dim=existing.dim,
                model_name=existing.model_name,
                corpus_sha256=existing.corpus_sha256,
                skipped=True,
            )

    active_embedder = embedder if embedder is not None else FastEmbedder(model_name=model_name)
    vectors_list: list[np.ndarray] = []
    for start in range(0, len(chunks), batch_size):
        batch_texts = [c.text for c in chunks[start : start + batch_size]]
        batch_vectors = np.asarray(active_embedder.embed(batch_texts), dtype=np.float32)
        if batch_vectors.ndim != 2 or batch_vectors.shape[0] != len(batch_texts):
            raise ValueError(
                f"Embedder returned shape {batch_vectors.shape} for {len(batch_texts)} texts."
            )
        vectors_list.append(batch_vectors)

    vectors = normalize_vectors(np.vstack(vectors_list))
    _save_embeddings_atomic(output_path, vectors, chunk_ids, model_name, corpus_sha)

    return EmbeddingBuildResult(
        output_path=output_path,
        total_chunks=len(chunks),
        embedded_count=len(chunks),
        dim=int(vectors.shape[1]),
        model_name=model_name,
        corpus_sha256=corpus_sha,
        skipped=False,
    )
