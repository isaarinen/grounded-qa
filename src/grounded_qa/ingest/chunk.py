"""Section-aware chunking with token budgets, overlap, and SHA-256 content hashes."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from grounded_qa.ingest.parse import Section

# Offline token heuristic close to BPE: letter runs, digit runs, or single symbols.
TOKEN_PATTERN = re.compile(r"[^\W\d_]+|\d+|[^\w\s]", re.UNICODE)
SLUG_PATTERN = re.compile(r"[^\w]+", re.UNICODE)


@dataclass(frozen=True)
class Chunk:
    """A chunk of source text with a stable ID and content hash."""

    id: str
    doc: str
    section: str
    text: str
    sha256: str


def token_spans(text: str) -> list[tuple[int, int]]:
    """Return character spans for each estimated token in ``text``."""
    return [(m.start(), m.end()) for m in TOKEN_PATTERN.finditer(text)]


def count_tokens(text: str) -> int:
    """Count estimated tokens deterministically without external model files."""
    return sum(1 for _ in TOKEN_PATTERN.finditer(text))


def slugify(text: str) -> str:
    """Turn a heading into a compact slug suitable for chunk IDs."""
    slug = SLUG_PATTERN.sub("-", text.strip().lower()).strip("-_")
    return slug or "section"


def _split_blocks(text: str) -> list[str]:
    """Split text into paragraph blocks while keeping fenced code blocks whole."""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False

    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("```"):
            current.append(line)
            if not in_fence:
                in_fence = True
            else:
                blocks.append("\n".join(current).strip())
                current = []
                in_fence = False
            continue

        if not in_fence and not line.strip():
            if current:
                blocks.append("\n".join(current).strip())
                current = []
        else:
            current.append(line)

    if current:
        blocks.append("\n".join(current).strip())
    return [b for b in blocks if b]


def _window_block(block: str, max_tokens: int) -> list[str]:
    """Split an oversized block into non-overlapping token windows by character spans."""
    spans = token_spans(block)
    windows: list[str] = []
    for start in range(0, len(spans), max_tokens):
        chunk_spans = spans[start : start + max_tokens]
        windows.append(block[chunk_spans[0][0] : chunk_spans[-1][1]].strip())
    return [w for w in windows if w]


def _overlap_prefix(prev_core_text: str, overlap_tokens: int) -> str:
    """Take trailing complete blocks (or trailing lines) up to ``overlap_tokens``."""
    if overlap_tokens <= 0:
        return ""
    blocks = _split_blocks(prev_core_text)
    selected: list[str] = []
    used = 0
    for block in reversed(blocks):
        btoks = count_tokens(block)
        if used + btoks > overlap_tokens and selected:
            break
        if btoks > overlap_tokens:
            break
        selected.append(block)
        used += btoks
        if used >= overlap_tokens:
            break

    if selected:
        return "\n\n".join(reversed(selected))

    # Fallback: a single oversized trailing block — overlap its trailing lines/tokens.
    last_block = blocks[-1] if blocks else ""
    spans = token_spans(last_block)
    if not spans:
        return ""
    start_tok = max(0, len(spans) - overlap_tokens)
    return last_block[spans[start_tok][0] :].strip()


def _pack_document_cores(
    doc_sections: list[Section], max_tokens: int, min_tokens: int
) -> list[tuple[str, str]]:
    """Pack a document's sections into non-overlapping (section_slug, core_text) pieces."""
    slug_counts: dict[str, int] = defaultdict(int)
    core_pieces: list[tuple[str, str]] = []
    pending_blocks: list[str] = []
    pending_slug = ""
    pending_tokens = 0

    def flush_pending() -> None:
        nonlocal pending_blocks, pending_slug, pending_tokens
        if pending_blocks:
            core_pieces.append((pending_slug, "\n\n".join(pending_blocks)))
        pending_blocks = []
        pending_slug = ""
        pending_tokens = 0

    for section in doc_sections:
        base_slug = slugify(section.section_path[-1] if section.section_path else section.title)
        slug_counts[base_slug] += 1
        occurrence = slug_counts[base_slug]
        section_slug = base_slug if occurrence == 1 else f"{base_slug}-{occurrence}"

        for block in _split_blocks(section.text):
            btoks = count_tokens(block)
            if btoks > max_tokens:
                flush_pending()
                for window in _window_block(block, max_tokens):
                    core_pieces.append((section_slug, window))
                continue

            too_big = pending_tokens + btoks > max_tokens and pending_tokens >= min_tokens
            if pending_blocks and too_big:
                flush_pending()

            if not pending_blocks:
                pending_slug = section_slug
            pending_blocks.append(block)
            pending_tokens += btoks

    flush_pending()
    return core_pieces


def chunk_sections(
    sections: Iterable[Section],
    *,
    max_tokens: int = 400,
    overlap_tokens: int = 80,
    min_tokens: int | None = None,
) -> list[Chunk]:
    """Chunk section records into ~``max_tokens`` pieces with overlap and stable IDs.

    - Blocks are packed greedily up to ``max_tokens`` without splitting code blocks.
    - Tiny sections/tails (below ``min_tokens``, default ``max_tokens // 4``) are
      packed together with neighboring sections of the same document rather than
      emitted as many tiny chunks.
    - Oversized single blocks (huge code blocks) are windowed by token spans.
    - Overlap is taken from the previous core chunk only (never compounded).
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if not 0 <= overlap_tokens < max_tokens:
        raise ValueError("overlap_tokens must satisfy 0 <= overlap_tokens < max_tokens")
    if min_tokens is None:
        min_tokens = max_tokens // 4
    if not 0 <= min_tokens < max_tokens:
        raise ValueError("min_tokens must satisfy 0 <= min_tokens < max_tokens")

    by_doc: dict[str, list[Section]] = defaultdict(list)
    for section in sections:
        by_doc[section.doc_id].append(section)

    chunks: list[Chunk] = []
    for doc_id, doc_sections in by_doc.items():
        core_pieces = _pack_document_cores(doc_sections, max_tokens, min_tokens)
        slug_chunk_index: dict[str, int] = defaultdict(int)
        prev_core = ""
        for core_slug, core_text in core_pieces:
            prefix = _overlap_prefix(prev_core, overlap_tokens) if prev_core else ""
            final_text = f"{prefix}\n\n{core_text}" if prefix else core_text
            n = slug_chunk_index[core_slug]
            slug_chunk_index[core_slug] += 1
            digest = hashlib.sha256(final_text.encode("utf-8")).hexdigest()
            chunks.append(
                Chunk(
                    id=f"{doc_id}#{core_slug}#{n}",
                    doc=doc_id,
                    section=core_slug,
                    text=final_text,
                    sha256=digest,
                )
            )
            prev_core = core_text

    return chunks


def write_chunks_jsonl(chunks: Iterable[Chunk], output_path: Path) -> int:
    """Write chunks to JSONL (UTF-8) and return the number written."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
            count += 1
    return count
