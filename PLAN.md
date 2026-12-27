# `grounded-qa` — verifiable-citation RAG with a regression eval runner

Question-answering service over the FastAPI official docs that **proves** its answers come from
real source passages, paired with an eval runner that scores whether changes improved accuracy
or broke something.

## Core idea

The LLM is *not trusted*. Every answer must contain **verbatim quotes with chunk IDs**, and a
verification layer independently proves each quote really exists in the indexed source
(fuzzy match ≥ threshold against the stored chunk text, backed by content hashes). The service
outputs a per-answer verdict: `verified / partially-verified / unverified` — provenance is
*checked*, not claimed. The eval runner then turns "did my change help?" into a diffable
scorecard instead of vibes.

## Decisions

- **Doc set:** FastAPI official docs (service itself runs on FastAPI — tidy story in the README)
- **LLM:** Groq + Qwen behind a thin OpenAI-compatible client, swappable via env vars
- **Retrieval:** hybrid BM25 + embeddings, fused with Reciprocal Rank Fusion
- **Stack:** Python, FastAPI, SQLite (FTS5) + persisted embeddings, pytest
- **Eval mode:** regression mode — compare two runs, fail on regressions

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

## 20-step roadmap

Each step ends with passing tests and a runnable artifact, so progress stays visible even
after a break — nothing stays half-wired for long. Steps 9 and 17 are the interview
ammunition: retrieval numbers early, then the A/B demo where the runner *catches* a
deliberately introduced regression.

### Phase 1 — Foundations (steps 1–5)

| # | Step | Outcome |
|---|------|---------|
| 1 | **Repo scaffold** — package layout (`ingest/`, `retrieval/`, `generation/`, `evals/`, `service/`), `pyproject.toml`, ruff + pre-commit, pytest wiring, `.env.example` (Groq key, model names), README skeleton | Clean, linted, testable empty project |
| 2 | **Doc fetcher** — script to download the FastAPI docs HTML into `data/raw/` as a cached, versioned snapshot; skip-if-exists logic | Reproducible corpus source |
| 3 | **HTML → structured text** — parser producing clean section records: `doc_id, title, section_path, text`; strips nav/code-noise, keeps headings hierarchy | `sections.jsonl` |
| 4 | **Section-aware chunker** — ~400-token chunks with overlap, stable IDs (`doc#section#n`), SHA-256 content hash per chunk; unit tests incl. edge cases (tiny sections, code blocks) | `chunks.jsonl` + tested module |
| 5 | **Index store** — SQLite schema: chunks table + FTS5 index; `index build` / `index stats` CLI commands; upsert-safe rebuilds | Indexed corpus queryable by BM25 |

### Phase 2 — Retrieval (steps 6–9)

| # | Step | Outcome |
|---|------|---------|
| 6 | **Embedding indexer** — `bge-small-en-v1.5` embeddings for all chunks, persisted to disk, load-on-demand; re-embed only on corpus change | Dense index artifact |
| 7 | **BM25 retriever** — FTS5-backed keyword search returning ranked chunks + scores; unit tests | First working retriever |
| 8 | **Dense retriever + RRF fusion** — embedding search + Reciprocal Rank Fusion of both lists; unit tests on synthetic rankings | Hybrid retriever behind one interface |
| 9 | **Retrieval-only eval seed** — small (~20 q) seed question list, compute recall@5 / MRR; `eval retrieve` CLI. First milestone: **numbers you can quote** | Retrieval scorecard |

### Phase 3 — Generation & provenance (steps 10–13)

| # | Step | Outcome |
|---|------|---------|
| 10 | **LLM provider layer** — thin OpenAI-compatible client (Groq + Qwen default via env), timeouts/retries, plus a deterministic `FakeLLM` for tests | Swappable model backend |
| 11 | **Quote-required generation** — prompt forcing answers to include verbatim quotes with chunk IDs; robust parser for the structured response | Raw grounded answers |
| 12 | **Provenance verifier** ⭐ — normalized fuzzy match (rapidfuzz) of every quote against the cited chunk's text + hash; per-evidence records `{quote, chunk_id, section, similarity, span}` → verdict `verified / partial / unverified`; adversarial tests with hallucinated quotes | The signature feature |
| 13 | **Pipeline orchestration** — question → retrieve → generate → verify, with one retry-on-unverified; end-to-end run from CLI | Working grounded-QA engine |

### Phase 4 — Evals (steps 14–17)

| # | Step | Outcome |
|---|------|---------|
| 14 | **Golden set v1** — authoring helpers + first ~30 questions (fact lookup + paraphrase) with expected sections, reviewed and versioned in `evals/golden.jsonl` | Ground truth baseline |
| 15 | **Unanswerable + multi-hop questions** — expand golden set; add refusal behavior to the pipeline (must say "not in the docs" instead of guessing) | Harder, honest eval set |
| 16 | **Full eval runner** — retrieval metrics + quote-verification rate + citation validity + LLM-as-judge semantic score + refusal precision + latency p50/p95; results JSON stamped with config hash + git state | `eval run` |
| 17 | **Regression compare mode** ⭐ — `eval compare` diffs last two runs, per-metric deltas, exit 1 on regression; demo with a real A/B (RRF vs BM25-only, reranker on/off) | CI-gateable change detector |

### Phase 5 — Service & polish (steps 18–20)

| # | Step | Outcome |
|---|------|---------|
| 18 | **FastAPI service** — `POST /ask` → `{answer, verdict, evidence[], latency}`, `GET /health`, Pydantic models, integration tests with `FakeLLM` | Deployable QA service |
| 19 | **Docker + CI** — Dockerfile/compose; GitHub Actions running pytest, lint, and a 5-question eval smoke | Production-grade repo |
| 20 | **Portfolio wrap-up** — README with architecture diagram, eval methodology write-up, before/after demo from step 17, tag `v0.1.0` | Portfolio-ready project |
