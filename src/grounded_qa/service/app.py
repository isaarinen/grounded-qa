"""Minimal FastAPI app factory (extended in later roadmap steps)."""

from fastapi import FastAPI

from grounded_qa import __version__


def create_app() -> FastAPI:
    """Build the FastAPI application."""
    app = FastAPI(title="grounded-qa", version=__version__)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    return app
