"""Parse downloaded FastAPI docs HTML into clean, hierarchy-aware section records."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath

from bs4 import BeautifulSoup, Tag

ARTICLE_SELECTOR = "article.md-content__inner"

NOISE_SELECTORS = (
    "nav",
    "aside",
    "header",
    "footer",
    "script",
    "style",
    "noscript",
    "button",
    "svg",
    ".md-nav",
    ".md-sidebar",
    ".md-header",
    ".md-footer",
    "a.headerlink",
    ".md-clipboard",
    ".linenos",
    "td.linenos",
    ".twemoji",
)

HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
LEAF_BLOCK_TAGS = {"p", "pre", "ul", "ol", "table", "summary", "dt", "dd"}


@dataclass(frozen=True)
class Section:
    """A single section of a documentation page with its heading hierarchy."""

    doc_id: str
    title: str
    section_path: list[str]
    text: str


def _clean_inline(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _render_pre(pre: Tag) -> str:
    code = pre.get_text().strip("\n")
    code = "\n".join(line.rstrip() for line in code.splitlines())
    return f"```\n{code}\n```" if code.strip() else ""


def _render_list(list_tag: Tag, depth: int = 0) -> list[str]:
    lines: list[str] = []
    items = list_tag.find_all("li", recursive=False)
    for idx, li in enumerate(items, start=1):
        direct_parts = [
            child.get_text() if isinstance(child, Tag) else str(child)
            for child in li.children
            if not (isinstance(child, Tag) and child.name in {"ul", "ol"})
        ]
        text = _clean_inline("".join(direct_parts))
        marker = "-" if list_tag.name == "ul" else f"{idx}."
        prefix = f"{'  ' * depth}{marker}"
        if text:
            lines.append(f"{prefix} {text}")
        for sublist in li.find_all(["ul", "ol"], recursive=False):
            lines.extend(_render_list(sublist, depth + 1))
    return lines


def _render_table(table: Tag) -> str:
    rows: list[str] = []
    for tr in table.find_all("tr"):
        cells = [_clean_inline(cell.get_text()) for cell in tr.find_all(["th", "td"])]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _render_block(tag: Tag) -> str:
    if tag.name == "pre":
        return _render_pre(tag)
    if tag.name in {"ul", "ol"}:
        return "\n".join(_render_list(tag))
    if tag.name == "table":
        return _render_table(tag)
    return _clean_inline(tag.get_text())


def _article_root(soup: BeautifulSoup) -> Tag:
    root = soup.select_one(ARTICLE_SELECTOR)
    if root is None:
        main = soup.find("main")
        if isinstance(main, Tag):
            return main
        raise ValueError("Could not find documentation article content in HTML.")
    if not isinstance(root, Tag):
        raise ValueError("Unexpected non-tag article root.")
    return root


def doc_id_from_relpath(relpath: str | Path | PurePosixPath) -> str:
    """Derive a clean document ID from a snapshot-relative HTML path."""
    posix = PurePosixPath(str(relpath).replace("\\", "/"))
    if posix.name == "index.html":
        parent = posix.parent.as_posix()
        return "index" if parent == "." else parent
    return posix.with_suffix("").as_posix()


def parse_html(html: str, doc_id: str) -> list[Section]:
    """Parse one HTML page into section records ordered by heading hierarchy.

    ``title`` is the page's ``<h1>`` (falling back to ``<title>``). ``section_path``
    lists the active heading texts from ``h1`` down to the section's own heading.
    Sections with no body text are omitted, but their heading still appears in the
    ``section_path`` of nested sections.
    """
    soup = BeautifulSoup(html, "html.parser")
    for selector in NOISE_SELECTORS:
        for el in soup.select(selector):
            el.decompose()

    # Site-wide collapsible promo repeated at the top of nearly every docs page.
    for details in soup.find_all("details"):
        summary = details.find("summary")
        if summary is not None and _clean_inline(summary.get_text()) == "AI coding agents":
            details.decompose()

    root = _article_root(soup)

    h1_tag = root.find("h1")
    if h1_tag is not None:
        title = _clean_inline(h1_tag.get_text())
    else:
        title_tag = soup.find("title")
        title = (
            _clean_inline(title_tag.get_text()).removesuffix(" - FastAPI") if title_tag else doc_id
        )

    stack: list[tuple[int, str]] = []
    sections: list[Section] = []
    buffer: list[str] = []
    consumed: set[int] = set()

    def flush() -> None:
        nonlocal buffer
        body = "\n\n".join(block for block in buffer if block).strip()
        if body:
            path = [text for _, text in stack] or ([title] if title else [])
            sections.append(Section(doc_id=doc_id, title=title, section_path=path, text=body))
        buffer = []

    for el in root.descendants:
        if not isinstance(el, Tag) or id(el) in consumed:
            continue

        if el.name in HEADING_TAGS:
            flush()
            level = HEADING_TAGS[el.name]
            heading_text = _clean_inline(el.get_text())
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading_text))
            consumed.update(id(d) for d in el.descendants if isinstance(d, Tag))
        elif el.name in LEAF_BLOCK_TAGS:
            block_text = _render_block(el)
            if block_text:
                buffer.append(block_text)
            consumed.update(id(d) for d in el.descendants if isinstance(d, Tag))

    flush()
    return sections


def find_snapshot_dir(raw_dir: Path, version: str | None = None) -> Path:
    """Resolve the snapshot directory from an explicit version or the latest pointer."""
    if version is not None:
        candidate = raw_dir / version
        if not candidate.is_dir():
            raise FileNotFoundError(f"Snapshot directory does not exist: {candidate}")
        return candidate

    pointer_path = raw_dir / "latest.json"
    if not pointer_path.is_file():
        raise FileNotFoundError(
            f"No latest.json pointer in {raw_dir}. Run `grounded-qa fetch-docs` first."
        )
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    candidate = raw_dir / pointer["version"]
    if candidate.is_dir():
        return candidate
    fallback = Path(pointer["snapshot_dir"])
    if fallback.is_dir():
        return fallback
    raise FileNotFoundError(f"Snapshot from latest.json not found for {raw_dir}")


def iter_snapshot_html_files(snapshot_dir: Path) -> list[Path]:
    """Return HTML files in deterministic order, preferring the manifest list."""
    manifest_path = snapshot_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rels = [rel for rel in manifest["files"] if rel.endswith(".html")]
        return [snapshot_dir / rel for rel in sorted(rels)]
    return sorted(p for p in snapshot_dir.rglob("*.html") if p.is_file())


def parse_snapshot(snapshot_dir: Path) -> list[Section]:
    """Parse every HTML page in a snapshot into section records."""
    sections: list[Section] = []
    for html_path in iter_snapshot_html_files(snapshot_dir):
        rel = html_path.relative_to(snapshot_dir)
        doc_id = doc_id_from_relpath(rel)
        html = html_path.read_text(encoding="utf-8")
        sections.extend(parse_html(html, doc_id))
    return sections


def write_sections_jsonl(sections: Iterable[Section], output_path: Path) -> int:
    """Write sections to JSONL (UTF-8) and return the number of records written."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as fh:
        for section in sections:
            fh.write(json.dumps(asdict(section), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_sections_jsonl(input_path: Path) -> list[Section]:
    """Read section records previously written by ``write_sections_jsonl``."""
    sections: list[Section] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                sections.append(Section(**json.loads(line)))
    return sections
