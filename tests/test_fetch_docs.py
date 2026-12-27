"""Unit tests for the versioned FastAPI docs fetcher (offline via MockTransport)."""

import hashlib
import json
from collections import Counter
from pathlib import Path, PurePosixPath

import httpx
import pytest
from typer.testing import CliRunner

from grounded_qa.cli import app as cli_app
from grounded_qa.ingest.fetch import (
    FetchResult,
    _get_with_retries,
    discover_urls,
    fetch_docs,
    manifest_is_valid,
    url_to_relpath,
    validate_version,
)

BASE = "https://fastapi.tiangolo.com"

SITEMAP = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>https://fastapi.tiangolo.com/</loc></url>
  <url><loc>https://fastapi.tiangolo.com/tutorial/</loc></url>
  <url><loc>https://fastapi.tiangolo.com/tutorial/first-steps/</loc></url>
  <url><loc>https://fastapi.tiangolo.com/about/</loc></url>
  <url><loc>https://fastapi.tiangolo.com/_llm-test/</loc></url>
  <url><loc>https://other.example.com/about/</loc></url>
</urlset>
"""


class FakeSite:
    """Stateful mock HTTP transport simulating PyPI and the FastAPI docs site."""

    def __init__(self) -> None:
        self.calls: Counter[str] = Counter()
        self.fail_status: dict[str, list[int]] = {}
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.calls[url] += 1

        statuses = self.fail_status.get(url)
        if statuses:
            status = statuses.pop(0)
            return httpx.Response(status, text="simulated error")

        if url.startswith("https://pypi.org/"):
            return httpx.Response(200, json={"info": {"version": "0.169.1"}})
        if url == f"{BASE}/sitemap.xml":
            return httpx.Response(200, text=SITEMAP)
        if url.startswith(BASE):
            html = f"<html><body>Content for {url}</body></html>".encode()
            return httpx.Response(200, content=html)
        return httpx.Response(404)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=self.transport)


@pytest.fixture
def site() -> FakeSite:
    return FakeSite()


def test_url_to_relpath() -> None:
    assert url_to_relpath("https://fastapi.tiangolo.com/") == PurePosixPath("index.html")
    assert url_to_relpath("https://fastapi.tiangolo.com") == PurePosixPath("index.html")
    assert url_to_relpath("https://fastapi.tiangolo.com/tutorial/first-steps/") == PurePosixPath(
        "tutorial/first-steps/index.html"
    )
    assert url_to_relpath("https://fastapi.tiangolo.com/special.html") == PurePosixPath(
        "special.html"
    )


def test_discover_urls_filters_and_limit() -> None:
    urls = discover_urls(SITEMAP, base_url=BASE)
    assert urls == [
        "https://fastapi.tiangolo.com/",
        "https://fastapi.tiangolo.com/about/",
        "https://fastapi.tiangolo.com/tutorial/",
        "https://fastapi.tiangolo.com/tutorial/first-steps/",
    ]
    assert discover_urls(SITEMAP, base_url=BASE, limit=2) == urls[:2]
    assert discover_urls(SITEMAP, base_url=BASE, include=("tutorial",)) == urls[2:]
    assert discover_urls(SITEMAP, base_url=BASE, exclude=("tutorial",)) == urls[:2]


@pytest.mark.parametrize("bad", ["../evil", "a/b", "", ".hidden", "1.0 beta"])
def test_validate_version_rejects_unsafe_names(bad: str) -> None:
    with pytest.raises(ValueError):
        validate_version(bad)


def test_fetch_docs_writes_versioned_snapshot(site: FakeSite, tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    with site.client() as client:
        result = fetch_docs(raw_dir, client=client)

    assert result.version == "0.169.1"
    assert result.skipped is False
    assert result.page_count == 4
    assert result.snapshot_dir == raw_dir / "0.169.1"

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["version"] == "0.169.1"
    assert manifest["page_count"] == 4
    assert list(manifest["files"]) == sorted(manifest["files"])
    assert f"{BASE}/index.html" not in manifest["files"]
    home_info = manifest["files"]["index.html"]
    home_bytes = (result.snapshot_dir / "index.html").read_bytes()
    assert hashlib.sha256(home_bytes).hexdigest() == home_info["sha256"]
    assert (result.snapshot_dir / "tutorial/first-steps/index.html").is_file()

    pointer = json.loads((raw_dir / "latest.json").read_text(encoding="utf-8"))
    assert pointer == {"version": "0.169.1", "snapshot_dir": str(result.snapshot_dir.resolve())}
    assert manifest_is_valid(result.snapshot_dir)


def test_skip_if_exists_avoids_all_downloads(site: FakeSite, tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    with site.client() as client:
        first = fetch_docs(raw_dir, version="0.169.1", client=client)
        site.calls.clear()

        second = fetch_docs(raw_dir, version="0.169.1", client=client)
        assert second.skipped is True
        assert second.page_count == 4
        assert second.snapshot_dir == first.snapshot_dir
        assert site.calls.total() == 0

        # Auto-resolved version still checks PyPI, but skips sitemap and HTML pages.
        third = fetch_docs(raw_dir, client=client)
        assert third.skipped is True
        assert sum(v for k, v in site.calls.items() if k.startswith(BASE)) == 0


def test_corrupted_cache_is_refetched(site: FakeSite, tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    with site.client() as client:
        first = fetch_docs(raw_dir, version="0.169.1", client=client)
        assert manifest_is_valid(first.snapshot_dir) is True

        about_file = first.snapshot_dir / "about/index.html"
        about_file.write_text("corrupted", encoding="utf-8")
        assert manifest_is_valid(first.snapshot_dir) is False

        site.calls.clear()
        second = fetch_docs(raw_dir, version="0.169.1", client=client)
        assert second.skipped is False
        assert (
            about_file.read_text(encoding="utf-8")
            == f"<html><body>Content for {BASE}/about/</body></html>"
        )
        assert site.calls.total() == 5  # sitemap + 4 pages (PyPI not needed with explicit version)


def test_force_redownloads_valid_cache(site: FakeSite, tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    with site.client() as client:
        fetch_docs(raw_dir, version="0.169.1", client=client)
        site.calls.clear()
        result = fetch_docs(raw_dir, version="0.169.1", force=True, client=client)

    assert result.skipped is False
    assert site.calls.total() == 5


def test_limit_and_filters(site: FakeSite, tmp_path: Path) -> None:
    with site.client() as client:
        result = fetch_docs(
            tmp_path, version="1.0.0", include=("tutorial",), limit=1, client=client
        )

    assert result.page_count == 1
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert list(manifest["files"]) == ["tutorial/index.html"]


def test_failed_fetch_preserves_cache_and_cleans_staging(site: FakeSite, tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    bad_url = f"{BASE}/about/"
    with site.client() as client:
        first = fetch_docs(raw_dir, version="0.169.1", client=client)
        original_about = (first.snapshot_dir / "about/index.html").read_bytes()

        site.fail_status[bad_url] = [404]
        with pytest.raises(httpx.HTTPStatusError):
            fetch_docs(raw_dir, version="0.169.1", force=True, client=client)

        assert (first.snapshot_dir / "about/index.html").read_bytes() == original_about
        assert manifest_is_valid(first.snapshot_dir) is True
        assert not list(raw_dir.glob(".staging-*"))


def test_retries_on_5xx_and_transport_errors(site: FakeSite) -> None:
    flaky_url = f"{BASE}/flaky/"
    site.fail_status[flaky_url] = [503, 503]
    with site.client() as client:
        response = _get_with_retries(client, flaky_url, max_retries=2, backoff_seconds=0)
    assert response.status_code == 200
    assert site.calls[flaky_url] == 3

    missing_url = f"{BASE}/missing/"
    site.fail_status[missing_url] = [404]
    with site.client() as client, pytest.raises(httpx.HTTPStatusError):
        _get_with_retries(client, missing_url, max_retries=3, backoff_seconds=0)
    assert site.calls[missing_url] == 1  # 4xx is not retried


def test_cli_fetch_docs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: dict[str, object] = {}

    def fake_fetch_docs(raw_dir: Path, **kwargs: object) -> FetchResult:
        calls["raw_dir"] = raw_dir
        calls["kwargs"] = kwargs
        return FetchResult(
            version="1.2.3",
            snapshot_dir=raw_dir / "1.2.3",
            manifest_path=raw_dir / "1.2.3" / "manifest.json",
            page_count=7,
            skipped=False,
        )

    monkeypatch.setattr("grounded_qa.cli.fetch_docs", fake_fetch_docs)
    result = CliRunner().invoke(
        cli_app,
        [
            "fetch-docs",
            "--raw-dir",
            str(tmp_path),
            "--version",
            "1.2.3",
            "--limit",
            "7",
            "--exclude",
            "release-notes",
            "--exclude",
            "translations",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Downloaded: 7 pages" in result.stdout
    assert str(tmp_path) in result.stdout
    assert calls["raw_dir"] == tmp_path
    assert isinstance(calls["kwargs"], dict)
    assert calls["kwargs"]["exclude"] == ("release-notes", "translations")


def test_cli_fetch_docs_cached_and_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fake_cached(raw_dir: Path, **kwargs: object) -> FetchResult:
        return FetchResult(
            version="1.2.3",
            snapshot_dir=raw_dir / "1.2.3",
            manifest_path=raw_dir / "1.2.3" / "manifest.json",
            page_count=5,
            skipped=True,
        )

    monkeypatch.setattr("grounded_qa.cli.fetch_docs", fake_cached)
    ok = CliRunner().invoke(
        cli_app, ["fetch-docs", "--raw-dir", str(tmp_path), "--version", "1.2.3"]
    )
    assert ok.exit_code == 0
    assert "Already cached (skipped download): 5 pages" in ok.stdout

    def fake_fail(raw_dir: Path, **kwargs: object) -> FetchResult:
        raise ValueError("No documentation URLs matched the sitemap filters.")

    monkeypatch.setattr("grounded_qa.cli.fetch_docs", fake_fail)
    err = CliRunner().invoke(
        cli_app, ["fetch-docs", "--raw-dir", str(tmp_path), "--version", "1.2.3"]
    )
    assert err.exit_code == 1
    assert "Failed to fetch docs" in err.output
