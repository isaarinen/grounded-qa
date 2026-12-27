"""Smoke tests for the repository scaffold."""

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from grounded_qa import __version__
from grounded_qa.cli import app as cli_app
from grounded_qa.config import Settings
from grounded_qa.service.app import create_app


def test_version() -> None:
    assert __version__ == "0.1.0"


def test_settings_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.llm_base_url == "https://api.groq.com/openai/v1"
    assert "qwen" in settings.llm_model.lower()
    assert settings.retrieval_top_k > 0


def test_llm_api_key_fallback() -> None:
    settings = Settings(_env_file=None, groq_api_key="gsk_test", llm_api_key="")
    assert settings.resolved_llm_api_key == "gsk_test"
    settings_override = Settings(_env_file=None, groq_api_key="gsk_test", llm_api_key="sk_override")
    assert settings_override.resolved_llm_api_key == "sk_override"


def test_health_endpoint() -> None:
    client = TestClient(create_app())
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__}


def test_cli_check_config() -> None:
    result = CliRunner().invoke(cli_app, ["check-config"])
    assert result.exit_code == 0
    assert "LLM model:" in result.stdout
