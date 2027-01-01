"""Shared retriever interface and result types for keyword, dense, and hybrid search."""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk with its retrieval score (higher is better)."""

    id: str
    doc: str
    section: str
    text: str
    sha256: str
    score: float


@runtime_checkable
class Retriever(Protocol):
    """Common interface for all retrievers used by RRF fusion and the pipeline."""

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Return up to ``top_k`` ranked chunks, best match first."""
        ...
