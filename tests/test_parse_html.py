"""Tests for HTML → section record parsing (step 3)."""

import json
from dataclasses import asdict
from pathlib import Path, PurePosixPath

import pytest
from typer.testing import CliRunner

from grounded_qa.cli import app as cli_app
from grounded_qa.ingest.parse import (
    doc_id_from_relpath,
    find_snapshot_dir,
    parse_html,
    parse_snapshot,
    write_sections_jsonl,
)

SAMPLE_HTML = """
<!DOCTYPE html>
<html>
<head><title>First Steps - FastAPI</title><style>NAV_SENTINEL_STYLE</style></head>
<body>
<header class="md-header">NAV_SENTINEL_HEADER</header>
<nav class="md-nav">NAV_SENTINEL_NAV</nav>
<aside class="md-sidebar">NAV_SENTINEL_SIDEBAR</aside>
<main class="md-main">
  <article class="md-content__inner md-typeset">
    <h1 id="first-steps">First Steps<a class="headerlink" href="#first-steps">&para;</a></h1>
    <details><summary>AI coding agents</summary><p>AI_BOILERPLATE_SENTINEL</p></details>
    <p>Copy that to a file <code>main.py</code>. See <a href="/docs/">the docs</a>.</p>
    <div class="highlight"><pre><span></span><code><span id="__span-0-1">from fastapi import FastAPI
</span><span id="__span-0-2">
</span><span id="__span-0-3">app = FastAPI()
</span></code></pre></div>
    <ul>
      <li>first item<ul><li>nested item</li></ul></li>
      <li>second item</li>
    </ul>
    <div class="admonition tip">
      <p class="admonition-title">Tip</p>
      <p>Use <code>uvicorn</code> to serve.</p>
    </div>
    <h2 id="empty-parent">Empty Parent<a class="headerlink" href="#empty-parent">&para;</a></h2>
    <h3 id="child-heading">Child Heading</h3>
    <p>child body</p>
    <h2 id="next-section">Next Section</h2>
    <script>NAV_SENTINEL_SCRIPT</script>
    <table>
      <tr><th>Name</th><th>Type</th></tr>
      <tr><td>item_id</td><td>int</td></tr>
    </table>
    <p>button noise<button>Copy</button>after</p>
  </article>
</main>
<footer class="md-footer">NAV_SENTINEL_FOOTER</footer>
</body>
</html>
"""


def test_parse_html_hierarchy_and_fields() -> None:
    sections = parse_html(SAMPLE_HTML, "tutorial/first-steps")

    assert len(sections) == 3
    intro, child, next_sec = sections

    assert intro.doc_id == "tutorial/first-steps"
    assert intro.title == "First Steps"
    assert intro.section_path == ["First Steps"]
    assert "Copy that to a file main.py. See the docs." in intro.text
    assert "```\nfrom fastapi import FastAPI\n\napp = FastAPI()\n```" in intro.text
    assert "- first item\n  - nested item\n- second item" in intro.text
    assert "Tip" in intro.text and "Use uvicorn to serve." in intro.text
    assert intro.text.count("Use uvicorn to serve.") == 1

    assert child.title == "First Steps"
    assert child.section_path == ["First Steps", "Empty Parent", "Child Heading"]
    assert child.text == "child body"

    assert next_sec.section_path == ["First Steps", "Next Section"]
    assert "Name | Type" in next_sec.text
    assert "item_id | int" in next_sec.text
    assert "button noise" in next_sec.text
    assert "Copy" not in next_sec.text

    for section in sections:
        record = asdict(section)
        assert set(record) == {"doc_id", "title", "section_path", "text"}
        serialized = json.dumps(record)
        for sentinel in ("NAV_SENTINEL", "AI_BOILERPLATE_SENTINEL", "¶", "__span-"):
            assert sentinel not in serialized


def test_parse_html_inline_spacing() -> None:
    html = (
        "<article class='md-content__inner'><h1>API</h1>"
        "<p>Use <code>int</code>-typed values.</p></article>"
    )
    sections = parse_html(html, "api")
    assert sections[0].text == "Use int-typed values."


def test_parse_html_main_fallback_and_empty_page() -> None:
    html = (
        "<html><head><title>Async - FastAPI</title></head><body>"
        "<main><p>Some intro text without heading.</p></main></body></html>"
    )
    sections = parse_html(html, "async")
    assert len(sections) == 1
    assert sections[0].title == "Async"
    assert sections[0].section_path == ["Async"]
    assert sections[0].text == "Some intro text without heading."

    with pytest.raises(ValueError):
        parse_html("<html><body><div>no content</div></body></html>", "empty")


@pytest.mark.parametrize(
    ("relpath", "expected"),
    [
        ("index.html", "index"),
        (PurePosixPath("tutorial/first-steps/index.html"), "tutorial/first-steps"),
        ("reference/fastapi.html", "reference/fastapi"),
        (Path("foo/bar.html"), "foo/bar"),
    ],
)
def test_doc_id_from_relpath(relpath: str | Path | PurePosixPath, expected: str) -> None:
    assert doc_id_from_relpath(relpath) == expected


def test_find_snapshot_dir(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    snap = raw_dir / "0.169.1"
    snap.mkdir(parents=True)

    assert find_snapshot_dir(raw_dir, "0.169.1") == snap
    with pytest.raises(FileNotFoundError):
        find_snapshot_dir(raw_dir, "9.9.9")
    with pytest.raises(FileNotFoundError):
        find_snapshot_dir(raw_dir)

    (raw_dir / "latest.json").write_text(
        json.dumps({"version": "0.169.1", "snapshot_dir": str(snap)})
    )
    assert find_snapshot_dir(raw_dir) == snap


def test_parse_snapshot_and_jsonl(tmp_path: Path) -> None:
    snap = tmp_path / "raw" / "1.0.0"
    (snap / "a").mkdir(parents=True)
    (snap / "index.html").write_text(
        "<article class='md-content__inner'><h1>Home</h1><p>Ünicode body ✓</p></article>",
        encoding="utf-8",
    )
    (snap / "a" / "index.html").write_text(
        "<article class='md-content__inner'><h1>A</h1><p>alpha</p></article>", encoding="utf-8"
    )
    (snap / "unlisted.html").write_text(
        "<article class='md-content__inner'><h1>Unlisted</h1><p>nope</p></article>",
        encoding="utf-8",
    )
    (snap / "manifest.json").write_text(
        json.dumps({"files": {"index.html": {}, "a/index.html": {}}}), encoding="utf-8"
    )

    sections = parse_snapshot(snap)
    assert [s.doc_id for s in sections] == ["a", "index"]

    out = tmp_path / "processed" / "sections.jsonl"
    count = write_sections_jsonl(sections, out)
    assert count == 2
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1]) == asdict(sections[1])
    assert "Ünicode body ✓" in lines[1]  # not ASCII-escaped


def test_cli_parse_docs(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    snap = raw_dir / "1.2.3"
    snap.mkdir(parents=True)
    (snap / "index.html").write_text(
        SAMPLE_HTML.replace("<article", "<!--").replace("</article>", "-->"), encoding="utf-8"
    )
    (snap / "page.html").write_text(SAMPLE_HTML, encoding="utf-8")
    (raw_dir / "latest.json").write_text(
        json.dumps({"version": "1.2.3", "snapshot_dir": str(snap)}), encoding="utf-8"
    )
    output = tmp_path / "out" / "sections.jsonl"

    result = CliRunner().invoke(
        cli_app, ["parse-docs", "--raw-dir", str(raw_dir), "--output", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert "Parsed 1 documents into 3 sections" in result.stdout
    assert len(output.read_text(encoding="utf-8").splitlines()) == 3


def test_cli_parse_docs_missing_snapshot(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli_app, ["parse-docs", "--raw-dir", str(tmp_path), "--version", "missing"]
    )
    assert result.exit_code == 1
    assert "Failed to parse docs" in result.output
