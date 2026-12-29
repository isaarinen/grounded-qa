"""Unit tests for the section-aware chunker (step 4)."""

import hashlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from grounded_qa.cli import app as cli_app
from grounded_qa.ingest.chunk import (
    Chunk,
    chunk_sections,
    count_tokens,
    slugify,
    token_spans,
    write_chunks_jsonl,
)
from grounded_qa.ingest.parse import Section, read_sections_jsonl, write_sections_jsonl


def make_section(text: str, doc_id: str = "tutorial/demo", heading: str = "Demo") -> Section:
    return Section(doc_id=doc_id, title=heading, section_path=[heading], text=text)


def _word(index: int) -> str:
    # Three-letter lowercase tokens -> exactly one token under TOKEN_PATTERN.
    return "".join(chr(97 + (index // (26**k)) % 26) for k in range(3))


def para(words: int, label: str = "w") -> str:
    base = (sum(ord(ch) for ch in label) % 200) * 1000
    return " ".join(_word(base + i) for i in range(words))


def test_count_tokens_and_spans() -> None:
    text = "item_id = 42 + fastapi()"
    tokens = count_tokens(text)
    assert tokens > 0
    spans = token_spans(text)
    assert len(spans) == tokens
    assert text[spans[0][0] : spans[0][1]] == "item"


def test_slugify() -> None:
    assert slugify("Path parameters with types") == "path-parameters-with-types"
    assert slugify("Query Parameters!") == "query-parameters"
    assert slugify("---") == "section"


def test_ids_hashes_and_jsonl_fields() -> None:
    sections = [
        make_section(para(250, "a"), heading="First"),
        make_section(para(300, "b"), heading="Second"),
    ]
    chunks = chunk_sections(sections, max_tokens=400, overlap_tokens=50)
    assert len(chunks) >= 2

    seen_ids: set[str] = set()
    for chunk in chunks:
        assert chunk.id not in seen_ids
        seen_ids.add(chunk.id)
        parts = chunk.id.split("#")
        assert len(parts) == 3
        doc, section_slug, n = parts
        assert doc == chunk.doc
        assert section_slug == chunk.section
        assert n.isdigit()
        assert chunk.sha256 == hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
        assert 0 < count_tokens(chunk.text) <= 500

    assert chunks[0].id == "tutorial/demo#first#0"


def test_write_chunks_jsonl_and_fields(tmp_path: Path) -> None:
    chunks = chunk_sections([make_section("Hello world from FastAPI.")])
    out = tmp_path / "chunks.jsonl"
    assert write_chunks_jsonl(chunks, out) == 1
    record = json.loads(out.read_text(encoding="utf-8").strip())
    assert set(record) == {"id", "doc", "section", "text", "sha256"}
    assert record["id"] == chunks[0].id


def test_tiny_sections_merge_within_doc_but_not_across_docs() -> None:
    sections = [
        make_section("Alpha tiny content.", doc_id="doc1", heading="Tiny A"),
        make_section("Beta tiny content.", doc_id="doc1", heading="Tiny B"),
        make_section("Gamma tiny content.", doc_id="doc1", heading="Tiny C"),
        make_section("Other doc tiny.", doc_id="doc2", heading="Other"),
    ]
    chunks = chunk_sections(sections, max_tokens=400, overlap_tokens=20)
    doc1_chunks = [c for c in chunks if c.doc == "doc1"]
    doc2_chunks = [c for c in chunks if c.doc == "doc2"]
    assert len(doc1_chunks) == 1
    text = doc1_chunks[0].text
    assert (
        "Alpha tiny content." in text
        and "Beta tiny content." in text
        and "Gamma tiny content." in text
    )
    assert len(doc2_chunks) == 1
    assert "Alpha" not in doc2_chunks[0].text


def test_code_block_not_split_on_internal_blank_line() -> None:
    code = "```\ndef first():\n    return 1\n\ndef second():\n    return 2\n```"
    sections = [make_section(f"{para(100, 'intro')}\n\n{code}\n\n{para(100, 'after')}")]
    chunks = chunk_sections(sections, max_tokens=200, overlap_tokens=20)

    full_code_chunk = next(
        c for c in chunks if "def first():" in c.text and "def second():" in c.text
    )
    assert code in full_code_chunk.text


def test_oversized_code_block_windows() -> None:
    lines = "\n".join(f"value_{i} = compute_item_{i}()" for i in range(120))
    big_code = f"```\n{lines}\n```"
    sections = [make_section(big_code, heading="Big Code")]
    chunks = chunk_sections(sections, max_tokens=120, overlap_tokens=20)

    assert len(chunks) >= 2
    joined_cores = "".join(c.text for c in chunks)
    for i in range(120):
        assert f"value_{i}" in joined_cores
    for chunk in chunks:
        assert chunk.id.startswith("tutorial/demo#big-code#")
        assert count_tokens(chunk.text) <= 160


def test_overlap_is_applied_without_compounding() -> None:
    # 5 blocks of 120 exact tokens at max_tokens=300 -> cores [b0,b1], [b2,b3], [b4].
    blocks = [" ".join(_word(b * 1000 + i) for i in range(120)) for b in range(5)]
    sections = [make_section("\n\n".join(blocks), heading="Long")]
    chunks = chunk_sections(sections, max_tokens=300, overlap_tokens=60, min_tokens=100)

    assert len(chunks) == 3
    chunk2_tokens = chunks[1].text.split()
    chunk3_tokens = chunks[2].text.split()
    assert _word(1 * 1000 + 119) in chunk2_tokens  # overlap tail of block 1
    assert _word(0 * 1000 + 0) not in chunk2_tokens
    assert _word(3 * 1000 + 119) in chunk3_tokens  # overlap tail of block 3 (core 1)
    assert _word(1 * 1000 + 119) not in chunk3_tokens  # overlap from core 0 did not compound


def test_duplicate_headings_get_unique_ids() -> None:
    sections = [
        make_section(para(300, "x"), heading="Same Title"),
        make_section(para(300, "y"), heading="Same Title"),
    ]
    chunks = chunk_sections(sections, max_tokens=200, overlap_tokens=0, min_tokens=20)
    assert len(chunks) == 4
    assert len({c.id for c in chunks}) == 4
    assert "tutorial/demo#same-title-2#0" in {c.id for c in chunks}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_tokens": 0},
        {"max_tokens": 100, "overlap_tokens": 100},
        {"max_tokens": 100, "overlap_tokens": -1},
        {"max_tokens": 100, "min_tokens": 100},
        {"max_tokens": 100, "min_tokens": -1},
    ],
)
def test_invalid_parameters_raise(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        chunk_sections([make_section("text")], **kwargs)


def test_empty_input() -> None:
    assert chunk_sections([]) == []


def test_chunk_cli_end_to_end_and_missing_input(tmp_path: Path) -> None:
    sections_file = tmp_path / "sections.jsonl"
    write_sections_jsonl(
        [
            make_section(para(250, "p"), heading="One"),
            make_section(para(250, "q"), heading="Two"),
        ],
        sections_file,
    )
    # Confirm read helper round-trips.
    loaded = read_sections_jsonl(sections_file)
    assert len(loaded) == 2 and loaded[1].title == "Two"

    out_file = tmp_path / "chunks.jsonl"
    result = CliRunner().invoke(
        cli_app,
        [
            "chunk-docs",
            "--sections",
            str(sections_file),
            "--output",
            str(out_file),
            "--max-tokens",
            "200",
            "--overlap-tokens",
            "40",
        ],
    )
    assert result.exit_code == 0, result.output
    records = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert records and set(records[0]) == {"id", "doc", "section", "text", "sha256"}

    missing = CliRunner().invoke(
        cli_app,
        ["chunk-docs", "--sections", str(tmp_path / "missing.jsonl"), "--output", str(out_file)],
    )
    assert missing.exit_code == 1
    assert "Failed to chunk sections" in missing.output


def test_chunk_dataclass_is_frozen() -> None:
    c = Chunk(id="a#b#0", doc="a", section="b", text="t", sha256="x")
    with pytest.raises(AttributeError):
        c.text = "changed"  # type: ignore[misc]
