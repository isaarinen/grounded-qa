"""Command-line entry point for grounded-qa."""

import sqlite3
from pathlib import Path
from typing import Annotated

import httpx
import typer

from grounded_qa import __version__
from grounded_qa.config import get_settings
from grounded_qa.ingest.chunk import chunk_sections, write_chunks_jsonl
from grounded_qa.ingest.fetch import DEFAULT_SOURCE_BASE_URL, fetch_docs
from grounded_qa.ingest.parse import (
    find_snapshot_dir,
    parse_snapshot,
    read_sections_jsonl,
    write_sections_jsonl,
)
from grounded_qa.retrieval.bm25 import BM25Retriever
from grounded_qa.retrieval.embeddings import (
    DEFAULT_MODEL_NAME,
    LazyEmbeddingStore,
    build_embeddings,
)
from grounded_qa.retrieval.index import (
    build_index,
    compute_corpus_sha256,
    get_index_stats,
    read_chunks_jsonl,
    search_bm25,
)

app = typer.Typer(help="grounded-qa: verifiable-citation RAG over FastAPI docs.")
index_app = typer.Typer(help="Build, inspect, and query the SQLite/FTS5 chunk index.")
app.add_typer(index_app, name="index")
embed_app = typer.Typer(help="Build and inspect dense chunk embeddings.")
app.add_typer(embed_app, name="embed")


@app.callback()
def main() -> None:
    """Run grounded-qa commands."""


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command("check-config")
def check_config() -> None:
    """Validate settings loading and report key configuration (secrets redacted)."""
    settings = get_settings()
    typer.echo(f"LLM base URL: {settings.llm_base_url}")
    typer.echo(f"LLM model: {settings.llm_model}")
    typer.echo(f"Embedding model: {settings.embedding_model}")
    typer.echo(f"API key configured: {'yes' if settings.resolved_llm_api_key else 'no'}")


@app.command("fetch-docs")
def fetch_docs_command(
    version: Annotated[
        str | None,
        typer.Option("--version", help="Snapshot version (default: latest PyPI release)."),
    ] = None,
    raw_dir: Annotated[
        Path | None, typer.Option("--raw-dir", help="Directory for raw snapshots.")
    ] = None,
    source_base_url: Annotated[str, typer.Option("--source-base-url")] = DEFAULT_SOURCE_BASE_URL,
    force: Annotated[
        bool, typer.Option("--force", help="Re-download even if a valid snapshot exists.")
    ] = False,
    limit: Annotated[
        int | None, typer.Option("--limit", min=1, help="Fetch at most N pages (sorted order).")
    ] = None,
    include: Annotated[
        list[str] | None,
        typer.Option("--include", help="Only fetch URLs containing this substring (repeatable)."),
    ] = None,
    exclude: Annotated[
        list[str] | None,
        typer.Option("--exclude", help="Skip URLs containing this substring (repeatable)."),
    ] = None,
    workers: Annotated[int, typer.Option("--workers", min=1, max=32)] = 4,
) -> None:
    """Download FastAPI docs HTML into a cached, versioned snapshot."""
    target_dir = raw_dir or get_settings().raw_docs_dir
    try:
        result = fetch_docs(
            target_dir,
            version=version,
            source_base_url=source_base_url,
            force=force,
            limit=limit,
            include=tuple(include or ()),
            exclude=tuple(exclude or ()),
            workers=workers,
        )
    except (httpx.HTTPError, ValueError, OSError) as exc:
        typer.echo(f"Failed to fetch docs: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    status = "Already cached (skipped download)" if result.skipped else "Downloaded"
    typer.echo(f"{status}: {result.page_count} pages")
    typer.echo(f"Version: {result.version}")
    typer.echo(f"Snapshot: {result.snapshot_dir}")
    typer.echo(f"Manifest: {result.manifest_path}")


@app.command("parse-docs")
def parse_docs_command(
    raw_dir: Annotated[
        Path | None, typer.Option("--raw-dir", help="Directory containing raw snapshots.")
    ] = None,
    version: Annotated[
        str | None,
        typer.Option("--version", help="Snapshot version to parse (default: latest.json pointer)."),
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Output JSONL path.")
    ] = None,
) -> None:
    """Parse a raw HTML snapshot into clean section records in JSONL."""
    settings = get_settings()
    target_raw = raw_dir or settings.raw_docs_dir
    output_path = output or (settings.data_dir / "processed" / "sections.jsonl")
    try:
        snapshot_dir = find_snapshot_dir(target_raw, version)
        sections = parse_snapshot(snapshot_dir)
        count = write_sections_jsonl(sections, output_path)
    except (FileNotFoundError, ValueError, OSError) as exc:
        typer.echo(f"Failed to parse docs: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    doc_ids = {s.doc_id for s in sections}
    typer.echo(f"Parsed {len(doc_ids)} documents into {count} sections")
    typer.echo(f"Output: {output_path}")


@app.command("chunk-docs")
def chunk_docs_command(
    sections_path: Annotated[
        Path | None, typer.Option("--sections", help="Input sections.jsonl path.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Output chunks.jsonl path.")
    ] = None,
    max_tokens: Annotated[int, typer.Option("--max-tokens", min=1)] = 400,
    overlap_tokens: Annotated[int, typer.Option("--overlap-tokens", min=0)] = 80,
    min_tokens: Annotated[int | None, typer.Option("--min-tokens", min=0)] = None,
) -> None:
    """Split section records into ~400-token overlapping chunks with SHA-256 hashes."""
    settings = get_settings()
    input_path = sections_path or (settings.data_dir / "processed" / "sections.jsonl")
    output_path = output or (settings.data_dir / "processed" / "chunks.jsonl")
    try:
        sections = read_sections_jsonl(input_path)
        chunks = chunk_sections(
            sections,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            min_tokens=min_tokens,
        )
        count = write_chunks_jsonl(chunks, output_path)
    except (FileNotFoundError, ValueError, OSError) as exc:
        typer.echo(f"Failed to chunk sections: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    doc_ids = {c.doc for c in chunks}
    typer.echo(f"Chunked {len(doc_ids)} documents into {count} chunks")
    typer.echo(f"Output: {output_path}")


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{size} B"


@index_app.command("build")
def index_build_command(
    chunks_path: Annotated[
        Path | None, typer.Option("--chunks", help="Input chunks.jsonl path.")
    ] = None,
    db_path: Annotated[
        Path | None, typer.Option("--db", help="SQLite index database path.")
    ] = None,
) -> None:
    """Build or upsert the SQLite + FTS5 index from chunks.jsonl."""
    settings = get_settings()
    input_path = chunks_path or (settings.data_dir / "processed" / "chunks.jsonl")
    target_db = db_path or settings.index_db_path
    try:
        chunks = read_chunks_jsonl(input_path)
        stats = build_index(chunks, target_db)
    except (FileNotFoundError, ValueError, OSError, sqlite3.Error) as exc:
        typer.echo(f"Failed to build index: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Indexed {stats.total} chunks into {target_db}")
    typer.echo(
        f"Added: {stats.added}, updated: {stats.updated}, "
        f"unchanged: {stats.unchanged}, removed: {stats.removed}"
    )
    typer.echo(f"Corpus SHA-256: {stats.corpus_sha256}")


@index_app.command("stats")
def index_stats_command(
    db_path: Annotated[
        Path | None, typer.Option("--db", help="SQLite index database path.")
    ] = None,
) -> None:
    """Show row counts, FTS sync status, size, and corpus fingerprint of the index."""
    settings = get_settings()
    target_db = db_path or settings.index_db_path
    try:
        stats = get_index_stats(target_db)
    except (FileNotFoundError, ValueError, sqlite3.Error) as exc:
        typer.echo(f"Failed to read index stats: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Database: {stats['db_path']} ({_format_bytes(int(stats['db_size_bytes']))})")
    typer.echo(f"Documents: {stats['document_count']}")
    typer.echo(f"Chunks: {stats['chunk_count']}")
    typer.echo(f"FTS rows: {stats['fts_count']} (synced: {stats['fts_synced']})")
    typer.echo(f"Corpus SHA-256: {stats['corpus_sha256']}")
    typer.echo(f"Built at: {stats['built_at']}")
    typer.echo("Top documents by chunk count:")
    for item in stats["top_documents"]:
        typer.echo(f"  {item['doc']}: {item['chunks']}")


@index_app.command("search")
def index_search_command(
    query: Annotated[str, typer.Argument(help="BM25 keyword query.")],
    db_path: Annotated[
        Path | None, typer.Option("--db", help="SQLite index database path.")
    ] = None,
    limit: Annotated[int, typer.Option("--limit", "-k", min=1)] = 5,
) -> None:
    """Run a BM25 keyword query against the indexed chunks."""
    settings = get_settings()
    target_db = db_path or settings.index_db_path
    try:
        hits = search_bm25(target_db, query, limit=limit)
    except (FileNotFoundError, ValueError, sqlite3.Error) as exc:
        typer.echo(f"Search failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if not hits:
        typer.echo("No matches.")
        return
    for rank, hit in enumerate(hits, start=1):
        preview = hit.text.replace("\n", " ")[:120]
        typer.echo(f"{rank}. {hit.id} (bm25={hit.bm25:.2f}) [{hit.section}]")
        typer.echo(f"   {preview}")


@embed_app.command("build")
def embed_build_command(
    chunks_path: Annotated[
        Path | None, typer.Option("--chunks", help="Input chunks.jsonl path.")
    ] = None,
    output_path: Annotated[
        Path | None, typer.Option("--output", "-o", help="Output .npz embeddings path.")
    ] = None,
    model_name: Annotated[
        str, typer.Option("--model", help="Sentence embedding model name.")
    ] = DEFAULT_MODEL_NAME,
    batch_size: Annotated[int, typer.Option("--batch-size", min=1)] = 64,
) -> None:
    """Embed all chunks with bge-small-en-v1.5 and persist to .npz (skips if unchanged)."""
    settings = get_settings()
    input_path = chunks_path or (settings.data_dir / "processed" / "chunks.jsonl")
    target = output_path or settings.embeddings_path
    try:
        chunks = read_chunks_jsonl(input_path)
        result = build_embeddings(chunks, target, model_name=model_name, batch_size=batch_size)
    except (FileNotFoundError, ValueError, OSError) as exc:
        typer.echo(f"Failed to build embeddings: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if result.skipped:
        typer.echo(f"Already up to date (skipped embedding): {result.total_chunks} vectors")
    else:
        typer.echo(f"Embedded {result.embedded_count} chunks (skipped: False)")
    typer.echo(f"Model: {result.model_name}")
    typer.echo(f"Dimensions: {result.dim}")
    typer.echo(f"Corpus SHA-256: {result.corpus_sha256}")
    typer.echo(f"Output: {result.output_path}")


@embed_app.command("stats")
def embed_stats_command(
    embeddings_path: Annotated[
        Path | None, typer.Option("--embeddings", help="Embeddings .npz path.")
    ] = None,
    chunks_path: Annotated[
        Path | None, typer.Option("--chunks", help="chunks.jsonl path to compare fingerprint.")
    ] = None,
) -> None:
    """Show shape, model, and freshness of the persisted dense index artifact."""
    settings = get_settings()
    target = embeddings_path or settings.embeddings_path
    input_path = chunks_path or (settings.data_dir / "processed" / "chunks.jsonl")
    store = LazyEmbeddingStore(target)
    typer.echo(f"Loaded on startup: {store.loaded}")
    try:
        vectors = store.vectors
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Failed to read embeddings: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Shape: {vectors.shape}")
    typer.echo(f"Model: {store.model_name}")
    corpus_sha = store.corpus_sha256
    typer.echo(f"Stored corpus SHA-256: {corpus_sha}")

    if input_path.is_file():
        current_sha = compute_corpus_sha256(read_chunks_jsonl(input_path))
        typer.echo(f"Current chunks fingerprint match: {current_sha == corpus_sha}")


@app.command("retrieve")
def retrieve_command(
    query: Annotated[str, typer.Argument(help="Search query.")],
    db_path: Annotated[
        Path | None, typer.Option("--db", help="SQLite index database path.")
    ] = None,
    top_k: Annotated[int, typer.Option("--top-k", "-k", min=1)] = 5,
) -> None:
    """Retrieve top-k chunks with the BM25 retriever."""
    target_db = db_path or get_settings().index_db_path
    retriever = BM25Retriever(target_db, top_k=top_k)
    try:
        results = retriever.retrieve(query)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Retrieval failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if not results:
        typer.echo("No matching chunks.")
        return
    for rank, hit in enumerate(results, start=1):
        preview = hit.text.replace("\n", " ")[:120]
        typer.echo(f"{rank}. {hit.id} (score={hit.score:.3f}) [{hit.section}]")
        typer.echo(f"   {preview}")
