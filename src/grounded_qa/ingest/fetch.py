"""Download FastAPI docs HTML into cached, versioned snapshots."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import httpx

DEFAULT_SOURCE_BASE_URL = "https://fastapi.tiangolo.com"
PYPI_JSON_URL = "https://pypi.org/pypi/fastapi/json"
DEFAULT_EXCLUDE_PATTERNS = ("_llm-test",)
SITEMAP_NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
VERSION_PATTERN = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._-]*$")


@dataclass(frozen=True)
class FetchResult:
    """Summary of a snapshot fetch operation."""

    version: str
    snapshot_dir: Path
    manifest_path: Path
    page_count: int
    skipped: bool


def resolve_latest_version(client: httpx.Client, pypi_url: str = PYPI_JSON_URL) -> str:
    """Fetch the latest released FastAPI version from PyPI."""
    response = client.get(pypi_url)
    response.raise_for_status()
    return str(response.json()["info"]["version"])


def validate_version(version: str) -> str:
    """Ensure a version string is safe to use as a directory name."""
    if not VERSION_PATTERN.match(version):
        raise ValueError(f"Invalid snapshot version: {version!r}")
    return version


def discover_urls(
    sitemap_xml: str,
    base_url: str = DEFAULT_SOURCE_BASE_URL,
    include: tuple[str, ...] = (),
    exclude: tuple[str, ...] = (),
    limit: int | None = None,
) -> list[str]:
    """Parse sitemap URLs for a base host, applying substring filters deterministically."""
    base_netloc = urlparse(base_url).netloc
    root = ET.fromstring(sitemap_xml)
    excluded = (*DEFAULT_EXCLUDE_PATTERNS, *exclude)

    urls: set[str] = set()
    for loc in root.findall("sm:url/sm:loc", SITEMAP_NS):
        if not loc.text:
            continue
        url = loc.text.strip()
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or parsed.netloc != base_netloc:
            continue
        if any(pattern in url for pattern in excluded):
            continue
        if include and not any(pattern in url for pattern in include):
            continue
        urls.add(url)

    ordered = sorted(urls)
    if limit is not None:
        ordered = ordered[:limit]
    return ordered


def url_to_relpath(url: str) -> PurePosixPath:
    """Map a docs URL to a relative HTML file path inside the snapshot."""
    path = urlparse(url).path.lstrip("/")
    parts = PurePosixPath(path or "index.html").parts
    if ".." in parts:
        raise ValueError(f"Unsafe URL path in {url!r}")

    posix = PurePosixPath(*parts)
    if posix.name.endswith(".html"):
        return posix
    if path.endswith("/") or not posix.name:
        return posix / "index.html"
    return PurePosixPath(*posix.parent.parts, f"{posix.name}/index.html")


def manifest_is_valid(snapshot_dir: Path) -> bool:
    """Check that a snapshot has a manifest and every listed file matches its SHA-256."""
    manifest_path = snapshot_dir / "manifest.json"
    if not manifest_path.is_file():
        return False

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest["files"]
        if not files:
            return False
        for relpath, info in files.items():
            file_path = snapshot_dir / relpath
            if not file_path.is_file():
                return False
            data = file_path.read_bytes()
            if len(data) != info["size_bytes"]:
                return False
            if hashlib.sha256(data).hexdigest() != info["sha256"]:
                return False
    except (OSError, ValueError, KeyError, TypeError):
        return False

    return True


def _get_with_retries(
    client: httpx.Client, url: str, max_retries: int = 2, backoff_seconds: float = 0.5
) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = client.get(url)
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as exc:
            last_exc = exc
            if exc.response.status_code < 500:
                raise
        except httpx.TransportError as exc:
            last_exc = exc

        if attempt < max_retries:
            time.sleep(backoff_seconds * (2**attempt))

    assert last_exc is not None
    raise last_exc


def _write_latest_pointer(raw_dir: Path, version: str, snapshot_dir: Path) -> None:
    pointer = {"version": version, "snapshot_dir": str(snapshot_dir.resolve())}
    pointer_path = raw_dir / "latest.json"
    temp_pointer = raw_dir / "latest.json.tmp"
    temp_pointer.write_text(json.dumps(pointer, indent=2) + "\n", encoding="utf-8")
    temp_pointer.replace(pointer_path)


def fetch_docs(
    raw_dir: Path,
    *,
    version: str | None = None,
    source_base_url: str = DEFAULT_SOURCE_BASE_URL,
    force: bool = False,
    limit: int | None = None,
    include: tuple[str, ...] = (),
    exclude: tuple[str, ...] = (),
    workers: int = 4,
    timeout_seconds: float = 30.0,
    pypi_url: str = PYPI_JSON_URL,
    client: httpx.Client | None = None,
) -> FetchResult:
    """Fetch FastAPI docs HTML into ``raw_dir/<version>`` with skip-if-exists caching.

    Downloads are staged in a temporary directory and swapped in only after every
    page succeeds, so an interrupted fetch never clobbers a valid cached snapshot.
    """
    owns_client = client is None
    http_client = client or httpx.Client(
        timeout=timeout_seconds,
        follow_redirects=True,
        headers={
            "User-Agent": "grounded-qa-doc-fetcher/0.1 (+https://github.com/isaarinen/grounded-qa)"
        },
    )

    staging_dir: Path | None = None
    try:
        resolved_version = validate_version(
            version or resolve_latest_version(http_client, pypi_url)
        )
        snapshot_dir = raw_dir / resolved_version
        manifest_path = snapshot_dir / "manifest.json"

        if not force and manifest_is_valid(snapshot_dir):
            _write_latest_pointer(raw_dir, resolved_version, snapshot_dir)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            return FetchResult(
                version=resolved_version,
                snapshot_dir=snapshot_dir,
                manifest_path=manifest_path,
                page_count=int(manifest["page_count"]),
                skipped=True,
            )

        sitemap_response = _get_with_retries(
            http_client, f"{source_base_url.rstrip('/')}/sitemap.xml"
        )
        urls = discover_urls(
            sitemap_response.text,
            base_url=source_base_url,
            include=include,
            exclude=exclude,
            limit=limit,
        )
        if not urls:
            raise ValueError("No documentation URLs matched the sitemap filters.")

        staging_dir = raw_dir / f".staging-{resolved_version}-{id(http_client)}"
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        staging_dir.mkdir(parents=True)

        def fetch_one(url: str) -> tuple[str, str, str, int]:
            response = _get_with_retries(http_client, url)
            content = response.content
            relpath = url_to_relpath(url)
            dest = staging_dir / Path(str(relpath))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
            return str(relpath), url, hashlib.sha256(content).hexdigest(), len(content)

        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            results = list(executor.map(fetch_one, urls))

        files_manifest = {
            relpath: {"url": url, "sha256": digest, "size_bytes": size}
            for relpath, url, digest, size in sorted(results, key=lambda r: r[0])
        }
        manifest = {
            "version": resolved_version,
            "source_base_url": source_base_url,
            "fetched_at": datetime.now(UTC).isoformat(),
            "page_count": len(files_manifest),
            "files": files_manifest,
        }
        (staging_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        if snapshot_dir.exists():
            shutil.rmtree(snapshot_dir)
        staging_dir.rename(snapshot_dir)
        staging_dir = None
        _write_latest_pointer(raw_dir, resolved_version, snapshot_dir)

        return FetchResult(
            version=resolved_version,
            snapshot_dir=snapshot_dir,
            manifest_path=snapshot_dir / "manifest.json",
            page_count=len(files_manifest),
            skipped=False,
        )
    finally:
        if staging_dir is not None and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        if owns_client:
            http_client.close()
