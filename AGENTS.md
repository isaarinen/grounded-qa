# AGENTS.md

## Working rules for agents

Scope and changes:
- Do exactly what was asked — no extra files, refactors, dependencies, or "improvements" beyond the request.
- Make small, focused edits; don't rewrite files when a targeted change suffices.
- Don't delete or overwrite existing work without confirmation; treat unfamiliar content as intentional.
- Never hardcode API keys, tokens, or passwords

Verification and honesty:
- Verify before claiming done — re-read edited files and check for syntax errors;
- If uncertain about scope, ask rather than guess.

Commits:
- Every cohesive bunch of changes is its own commit: once a logical unit of work is complete and verified, commit it before starting the next bunch.
- Never mix unrelated changes in one commit, and never lump multiple bunches together into a single big commit.
- Write clear commit messages that describe what each specific bunch does.

Dependencies and environment:
- Add or remove dependencies with `uv add` / `uv remove` so `pyproject.toml` and `uv.lock` stay in sync; never `pip install` into `.venv` ad hoc.
- Never commit `.env` or secrets.
- Keep generated data artifacts uncommitted (`data/raw/`, `data/processed/`, SQLite DBs, embedding files); version only curated data such as golden questions in `data/evals/`.

Communication:
- Skip lengthy explanations of routine work; surface only decisions, risks, and assumptions you made.
