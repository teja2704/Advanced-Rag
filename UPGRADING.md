# Upgrading from an earlier version of this project

Earlier versions stored documents in one flat folder and indexed chunks without an `owner`. This version scopes every
document and every search to a user, so old chunks would silently disappear from search until migrated. The migration
is safe: it backs up first, never deletes a chunk before its replacement exists, and is idempotent (re-run it if it is
interrupted).

## Checklist (in this order)

1. **Stop the app** (`docker compose down`, or stop uvicorn). If this project is in Git, make a branch first.
2. **Copy the new files over the project, but keep these:** `.env`, `data/`, and your `.gitignore`.
   Make sure `.gitignore` contains at least:
   ```
   .env
   data/*
   !data/documents/
   data/documents/*
   !data/documents/.gitkeep
   evaluation/questions.json
   __pycache__/
   .pytest_cache/
   ```
3. **Install dependencies:** `pip install -r requirements.txt` (and `-r requirements-ocr.txt` for scanned files).
   MCP SDK 1.x and 2.x are both supported; no pin or downgrade is needed.
4. **Keep `.env` unchanged by default.** Existing `LLM_PROVIDER` is still supported. If your file also uses older
   `LLM_BASE_URL`, `LLM_API_KEY` or `LLM_MODEL` settings, preview their translation with
   `python -m app.migrate --env .env`; this writes a separate `.env.migrated` file without printing secrets.
   Review it before choosing `python -m app.migrate --env .env --write` (the original is backed up).
5. **Preview the data migration:** `python -m app.migrate --dry-run`
6. **Run it:** `python -m app.migrate` (add `--owner alice` if login is enabled and alice should own the old documents).
   It creates `data/backup-<timestamp>/`, moves files to `data/documents/<owner>/`, re-indexes them with the new
   pipeline, and keeps (adopts) any old chunk whose file is missing or unreadable.
7. **Start the app and verify:** your documents appear in the sidebar and a question returns cited sources.
8. **If login is enabled:** create hashed entries with `python -m app.auth hash <name>`. Plain-text passwords are refused.
9. **Rollback:** stop the app and restore `data/chroma` and `data/documents` from the backup folder.

## Notes

- Docker: the compose file now uses named volumes (`app_data`). To bring existing local `data/` in, copy it into the
  volume once, or run the migration locally before switching to Docker.
- If you set `EMBEDDING_MODEL`, old chunks live in a different collection: documents are re-indexed from their files,
  but chunks whose file no longer exists cannot be carried over. Migrate first with `EMBEDDING_MODEL` unset.
- The first request after migrating may be slower (embedding model and reranker warm up).
