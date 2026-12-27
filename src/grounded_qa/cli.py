"""Command-line entry point for grounded-qa."""

import typer

from grounded_qa import __version__
from grounded_qa.config import get_settings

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
