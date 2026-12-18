# Advanced RAG Chatbot (LangGraph · multi-provider · streaming · MCP)

Upload PDFs (including **scanned** ones), Word files, text, Markdown or images, then ask questions. Answers stream in live
with **numbered citations** (file, page, heading). Switch between **Ollama, Google Gemini, Hugging Face, Groq,
OpenRouter, any OpenAI-compatible server, or Claude** from the UI, per question. Python 3.10+ (OCR extras: 3.9 to 3.12).

## Architecture

```mermaid
flowchart LR
  subgraph PREP["1. Prepare documents"]
    U["Upload PDF, Word, text, Markdown or image"] --> X["loaders.load_sections<br/>Extract text and OCR scanned pages"]
    X --> C["ingest_file and chunk_text<br/>Sentence-boundary chunks with owner, page and heading"]
    C --> V["Chroma<br/>Dense vector index"]
    C --> K["SQLite FTS5<br/>BM25 keyword index"]
  end
  subgraph ASK["2. Answer a question"]
    Q["Question and conversation"] --> RW["rewrite_query<br/>Rewrite only with history; otherwise pass through"]
    RW --> S["retrieve<br/>Configured dense, BM25 or hybrid search<br/>Owner and optional document filter<br/>RRF fusion inside retrieval"]
    S --> RR["rerank<br/>Cross-encoder; falls back to RRF order"]
    RR --> G{"grade<br/>Enough evidence?"}
    G -- "owner KB is empty" --> N1["insufficient<br/>No documents indexed for this owner"]
    G -- "weak evidence, retry available" --> E["expand_query<br/>Alternative search query"] --> S
    G -- "weak evidence, retries exhausted" --> N2["insufficient<br/>Not enough information in the documents"]
    G -- "sufficient evidence" --> L["generate or stream_complete<br/>Ollama, Gemini, Hugging Face, Groq,<br/>OpenRouter, custom or Anthropic Claude"]
    L --> A["Return answer or stream tokens"]
    A --> CK["guard.validate_citations<br/>Remove invalid citation IDs and flag likely injection patterns"]
  end
  V --> S
  K --> S
```

`GET /api/graph` is the live graph generated from LangGraph. This README diagram adds detail inside the graph nodes;
the runtime endpoint is the source for the current node and edge structure.

### Design notes

- `rewrite_query` is always entered, but it calls the LLM to rewrite only when conversation history exists; without
  history it passes the current question through unchanged.
- `retrieve` uses the configured `RETRIEVAL_MODE` (`dense`, `bm25` or `hybrid`; default `hybrid`). Reciprocal Rank
  Fusion happens inside retrieval. `rerank` is a separate step and keeps the fused order if reranking is disabled,
  unavailable or fails.
- The empty-knowledge-base branch checks whether this owner has any indexed chunks. It skips query expansion and
  answer generation. If history exists, `rewrite_query` may still call the selected LLM before retrieval discovers
  the empty knowledge base. A document filter with no matches does not count as an empty owner knowledge base.
- Every dense and keyword retrieval is filtered by owner and, when supplied, selected document names. The small-KB
  grading rule also checks chunk count for the current owner only.
- `MAX_RETRIES` defaults to `1`, allowing at most one query-expansion retry.
- Citation checking removes out-of-range citation IDs. Prompt-injection detection is a pattern-based flag on excerpts,
  not a guarantee that every possible injection is detected.

| Concern | What it does |
|---|---|
| Ingestion | Page-aware PDFs, heading-aware Markdown/Word (incl. tables), sentence-boundary chunks, stable chunk IDs, content hash, safe re-upload (new version is indexed before old chunks are pruned). |
| Scanned files | PDF pages below `OCR_MIN_CHARS` and PNG/JPG uploads use OCR when `OCR_ENABLED=true` (RapidOCR, bundled models, no Tesseract). |
| Retrieval | `RETRIEVAL_MODE` selects dense vectors, BM25 on SQLite FTS5, or hybrid search (default); ranked lists are fused with RRF. Optional document filter (tick files in the UI). |
| Reranking | ONNX cross-encoder via fastembed; keeps the fused retrieval order when disabled, unavailable or failing. |
| Not guessing | Weak evidence triggers up to `MAX_RETRIES` alternative-query expansions, then an honest "not enough information". Empty owner knowledge bases skip expansion and answer generation. Tiny knowledge bases use owner-scoped evidence grading. |
| Follow-ups | `rewrite_query` rewrites only when conversation history exists; otherwise it uses the current question unchanged. |
| Answer safety | Citations are validated (invalid `[n]` removed); excerpts are untrusted data; text that looks like injected instructions is flagged in the UI. |
| Users | Optional login. Every chunk is tagged with its owner and **every query is filtered by owner inside the database**, so users cannot see each other's documents. |
| Languages | Set `EMBEDDING_MODEL` to a multilingual model for non-English documents. |

## Quick start (Docker, free local model)

```bash
docker compose up -d --build        # also downloads the Ollama model automatically (first time takes a few minutes)
```
Create `.env` from `.env.example` only if `.env` does not already exist. Keep your existing `.env` so its API keys
and local settings are preserved.
Open http://localhost:8000. Watch the model download with `docker compose logs -f ollama-init`.
Data lives in Docker volumes (`app_data`), so it survives restarts and rebuilds.

## Quick start (no Docker)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-ocr.txt                      # optional: scanned PDFs and images
ollama pull llama3.2                                     # if using Ollama
uvicorn app.main:app --reload
```
Create `.env` from `.env.example` only when no `.env` exists; preserve existing keys and settings.

## Providers

| Provider | `.env` | Notes |
|---|---|---|
| Ollama | `OLLAMA_MODEL` | Local, free. Installed models appear in the UI. |
| Gemini | `GEMINI_API_KEY`, `GEMINI_MODEL` | Key from Google AI Studio (OpenAI-compatible endpoint). |
| Hugging Face | `HF_TOKEN`, `HF_MODEL` | HF Inference router; the model must be served by a provider you have enabled. |
| Groq / OpenRouter | `GROQ_API_KEY` / `OPENROUTER_API_KEY` | Free tiers exist; limits change. |
| Custom | `CUSTOM_BASE_URL`, `CUSTOM_API_KEY`, `CUSTOM_MODEL` | LM Studio, vLLM, llama.cpp server... |
| Claude | `ANTHROPIC_API_KEY` | Optional. |

Default model names change over time: if a provider rejects one, set its `*_MODEL` variable or type a model in the UI.
Keys are read only from `.env`; they never reach the browser. A missing key fails immediately with a clear message.

## Login (optional)

Leave `USERS` empty on localhost: no login. To require it, create a **hashed** entry for each user (plain-text
passwords are refused and the app will not start with them):

```bash
python -m app.auth hash alice      # asks for a password, prints: alice:pbkdf2:300000:...
```
```
USERS=alice:pbkdf2:300000:...,bob:pbkdf2:300000:...
```
Sessions are signed cookies (HttpOnly, SameSite=Lax), failed logins are throttled, and API clients can use
`Authorization: Bearer <token>` from `/api/login`. **Serving it beyond your own machine:** put it behind HTTPS
(Caddy/nginx/Cloudflare Tunnel) and set `COOKIE_SECURE=true`.

## Tune and verify with your own questions

```bash
cp evaluation/questions.example.json evaluation/questions.json        # write 20-50 real questions
python -m evaluation.run_eval evaluation/questions.json               # retrieval quality + suggested thresholds
python -m evaluation.run_answer_eval evaluation/questions.json --provider gemini   # faithfulness / refusal / citations
```
- `run_eval` compares dense / BM25 / hybrid / hybrid+rerank (hit@k, MRR) and **calibrates `MIN_DENSE_SCORE` /
  `MIN_BM25_SCORE`** from your answerable vs unanswerable questions (empty `expected_sources` = unanswerable).
- `run_answer_eval` checks refusals, source hits, citations, `must_include` facts, and uses an LLM judge for
  faithfulness, relevance and completeness. Use a strong judge model.
- In Docker: `docker compose exec app python -m evaluation.run_eval evaluation/questions.json`.

## MCP server

```bash
python -m app.mcp.server            # stdio   (--http for streamable HTTP)
```
Tools: `search_documents`, `ask_question`, `list_documents`, `add_document`, `delete_document`. It acts as the user in
`MCP_USER` (default: the single local user), so it only sees that user's documents.
```json
{"mcpServers": {"rag-knowledge-base": {
  "command": "/abs/path/.venv/bin/python", "args": ["-m", "app.mcp.server"], "cwd": "/abs/path/rag-chatbot"}}}
```

## Upgrading from an earlier version

See [UPGRADING.md](UPGRADING.md). In short: keep `.env` and `data/`, preview the migration, then run it if existing documents need conversion.

## Operations

- **Change embedding model:** set `EMBEDDING_MODEL`, then `python -m app.rag.ingest --all` (separate collection per model; vectors are never mixed).
- **Repair/rebuild keyword index:** automatic at startup if it disagrees with the vector store.
- **Backups:** copy the `data/` directory (or the `app_data` volume).
- **Health check:** `GET /api/health`. **Pipeline diagram:** `GET /api/graph`.
- **Limits:** uploads capped by `MAX_UPLOAD_MB`; questions by `MAX_QUESTION_CHARS`; history trimmed to 10 turns.

## Honest limits

- Very large PDFs are indexed synchronously (the upload request waits); OCR of long scans can take minutes.
- A 3B local model is weaker than a hosted one; faithfulness depends on the model. Measure with `run_answer_eval`.
- OCR quality depends on scan quality; handwriting is not supported.
- This is a single-process app: for many concurrent users, run several workers behind a proxy and move Chroma to its server mode.
