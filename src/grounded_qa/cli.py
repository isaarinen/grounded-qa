"""Command-line entry point for grounded-qa."""

from pathlib import Path
from typing import Annotated

import httpx
import typer

from grounded_qa import __version__
from grounded_qa.config import get_settings
from grounded_qa.ingest.fetch import DEFAULT_SOURCE_BASE_URL, fetch_docs
from grounded_qa.ingest.parse import find_snapshot_dir, parse_snapshot, write_sections_jsonl

app = typer.Typer(help="grounded-qa: verifiable-citation RAG over FastAPI docs.")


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
