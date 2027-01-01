# grounded-qa

Verifiable-citation RAG over the official FastAPI documentation, paired with a regression
eval runner. The LLM is not trusted: every answer must cite verbatim quotes and chunk IDs,
and an independent verification layer checks each quote against the indexed source text
(fuzzy match ≥ threshold + SHA-256 content hashes). Provenance is *checked*, not claimed.

## Status

Step 7 of 20 complete — BM25 retriever working. See [`PLAN.md`](PLAN.md) for the full roadmap.

- [x] Phase 1 — Foundations
  - [x] 1. Repo scaffold
  - [x] 2. Doc fetcher
  - [x] 3. HTML → structured text
  - [x] 4. Section-aware chunker
  - [x] 5. Index store (SQLite + FTS5)
- [ ] Phase 2 — Retrieval (steps 6–9)
  - [x] 6. Embedding indexer
  - [x] 7. BM25 retriever
  - [ ] 8. Dense retriever + RRF fusion
  - [ ] 9. Retrieval-only eval seed
- [ ] Phase 3 — Generation & provenance (steps 10–13)
- [ ] Phase 4 — Evals (steps 14–17)
- [ ] Phase 5 — Service & polish (steps 18–20)

## Architecture

```
┌─ ingest ──────────────┐   ┌─ index (SQLite) ──────────┐
│ fetch docs → clean →  │ → │ chunks table (id, doc,    │
│ section-aware chunker │   │ section, text, sha256)    │
│ ~400 tok, overlap     │   │ + FTS5 (BM25)             │
└───────────────────────┘   │ + embedding matrix        │
                            └──────────┬────────────────┘
                                       │ RRF fusion (BM25 ⋈ dense)
                            ┌─ retrieval ─┴─┐
                            │ top-k + scores │
                            └──────┬─────────┘
                                   │
                    ┌─ generation ─┴─────────────┐
                    │ LLM (Groq/Qwen, swappable) │
                    │ must emit quotes + chunk IDs│
                    └──────┬──────────────────────┘
                           │
                    ┌─ provenance verifier ─────────────┐
                    │ each quote → fuzzy match vs chunk │
                    │ → verdict + evidence spans        │
                    └──────┬────────────────────────────┘
                           │
                    FastAPI: POST /ask → {answer, verdict, evidence[], latency}
```

## Stack

Python 3.12+, FastAPI, SQLite (FTS5 BM25) + `bge-small-en-v1.5` dense embeddings with
Reciprocal Rank Fusion, Groq-hosted Qwen via an OpenAI-compatible client, `rapidfuzz`
provenance verification, and pytest.

## Project layout

```
src/grounded_qa/
├── ingest/       # fetch FastAPI docs, parse HTML sections, chunk, build SQLite index
├── retrieval/    # BM25 + dense retrievers and RRF fusion
├── generation/   # LLM client, quote-grounded prompting, provenance verifier, pipeline
├── evals/        # golden set, metrics, eval runner, regression compare
├── service/      # FastAPI HTTP service
├── config.py     # environment-backed settings
└── cli.py        # `grounded-qa` CLI entry point
tests/            # pytest suite
data/             # raw snapshots, processed chunks/embeddings, golden sets
```

## Getting started

We use [`uv`](https://docs.astral.sh/uv/) for environments and dependency management.

```bash
# Install runtime + dev dependencies (uses Python 3.12 via .python-version)
uv sync --extra dev

# Configure environment
cp .env.example .env  # fill in GROQ_API_KEY

# Run tests and linter
uv run pytest
uv run ruff check .
uv run ruff format --check .

# Enable pre-commit hooks (once per clone)
uv run pre-commit install

# Try the runnable entry points
uv run grounded-qa check-config

# Download the FastAPI docs into a cached, versioned snapshot (skips if already cached)
uv run grounded-qa fetch-docs
# Re-download, pin a label, or take a filtered subset:
# uv run grounded-qa fetch-docs --force --include tutorial --limit 20

# Parse the snapshot into clean, hierarchy-aware sections (data/processed/sections.jsonl)
uv run grounded-qa parse-docs

# Chunk sections into ~400-token overlapping chunks with stable IDs and SHA-256 hashes
uv run grounded-qa chunk-docs

# Build (upsert-safe) the SQLite + FTS5 index, inspect stats, and try a BM25 search
uv run grounded-qa index build
uv run grounded-qa index stats
uv run grounded-qa index search "dependency injection security" --limit 3

# Compute bge-small-en-v1.5 embeddings (persisted to data/processed/embeddings.npz)
# Re-runs skip embedding when the corpus fingerprint and model are unchanged.
uv run grounded-qa embed build
uv run grounded-qa embed stats

# Retrieve top-k chunks with the FTS5 BM25 retriever
uv run grounded-qa retrieve "how to add response headers" --top-k 3

uv run uvicorn --factory grounded_qa.service.app:create_app --reload
# GET http://127.0.0.1:8000/health → {"status":"ok","version":"0.1.0"}
```

## Configuration

Settings are read from environment variables or `.env` (see [`.env.example`](.env.example)).
The LLM client targets any OpenAI-compatible endpoint via `LLM_BASE_URL`, `LLM_API_KEY`
(falling back to `GROQ_API_KEY`), and `LLM_MODEL`.

## License

MIT
