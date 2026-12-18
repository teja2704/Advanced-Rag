# Advanced RAG Chatbot (LangGraph · multi-provider · streaming · MCP)

[![Tests](https://github.com/teja2704/Advanced-Rag/actions/workflows/tests.yml/badge.svg)](https://github.com/teja2704/Advanced-Rag/actions/workflows/tests.yml)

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

## Step-by-step: get your first grounded answer

This walkthrough takes you from a fresh checkout to an answer with document citations. Use either the Python path or the Docker path; both open the same web interface.

### 1. Clone the repository

```powershell
git clone https://github.com/teja2704/Advanced-Rag.git
Set-Location Advanced-Rag
```

Run the commands below from the repository root. Python 3.11 is a good default. The main app supports Python 3.10 and newer; the optional OCR packages support Python 3.9 through 3.12.

### 2. Create your local configuration

If you do not already have a `.env`, copy the example and edit it:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

For Gemini, set these entries in `.env`:

```dotenv
DEFAULT_PROVIDER=gemini
GEMINI_API_KEY=your-key-from-google-ai-studio
GEMINI_MODEL=gemini-2.5-flash
```

Replace the placeholder with your own key. Keep `.env` private; it is ignored by Git. The app reads provider settings at startup, so restart it after changing `.env`. To use a different provider, choose its name for `DEFAULT_PROVIDER` and add that provider's key as described in the [Providers](#providers) table. You can also switch providers in the UI for each question.

### 3A. Run with Python

Create a virtual environment and install the app:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

OCR support is optional for ordinary text PDFs, Word, text, and Markdown files. Install it if you need OCR for scanned PDF pages or images:

```powershell
pip install -r requirements-ocr.txt
```

If you choose Ollama, install and start Ollama separately, then download the default model once:

```powershell
ollama pull llama3.2
```

Start the web app from the repository root:

```powershell
uvicorn app.main:app --reload
```

### 3B. Or run with Docker Compose

Docker Desktop with Compose is required. Create `.env` first if you need to configure Gemini or another hosted provider.

For the default local Ollama setup, Compose starts the app and Ollama and downloads `llama3.2` on first run:

```powershell
docker compose up -d --build
docker compose logs -f ollama-init
```

For a hosted provider such as Gemini, you can start only the app container and skip the Ollama download:

```powershell
docker compose up -d --build --no-deps app
```

View app logs with `docker compose logs -f app`. Stop the containers with `docker compose down`; the named data volumes remain available for the next start. Docker installs the OCR dependencies in the image. GPU access is optional; Ollama can run on CPU, though local model speed depends on your hardware.

Compose binds the app and Ollama ports to localhost. They are not directly exposed to other devices or the public internet. For a public deployment, use an HTTPS reverse proxy, configure hashed `USERS`, set a persistent `SECRET_KEY`, and set `COOKIE_SECURE=true`.

### Public VPS deployment with HTTPS

The production Compose file keeps the app and Ollama off public host ports. Caddy publishes ports 80 and 443, obtains the HTTPS certificate for `DOMAIN`, and proxies requests to the app. Login and secure cookies are required by this configuration.

1. Point a DNS `A` or `AAAA` record for your domain to the server. Allow inbound TCP ports 80 and 443; allow UDP 443 for HTTP/3 if desired.
2. Copy `.env.production.example` to `.env.production` on the server. Set `DOMAIN`, your provider key, and a user password hash. Generate the hash with `python -m app.auth hash admin`; generate `SECRET_KEY` with `python -c "import secrets; print(secrets.token_urlsafe(48))"`. Keep `.env.production` private and out of Git.
3. From the repository directory, build and start the stack:

   ```bash
   docker compose --env-file .env.production -f docker-compose.production.yml up -d --build
   ```

4. Open `https://<your-domain>` and sign in with the account whose hash you configured. Check startup with `docker compose --env-file .env.production -f docker-compose.production.yml logs -f caddy app`.

The app data, embedding cache, and Caddy certificate state use named Docker volumes and survive container recreation. Back up the `app_data` and `caddy_data` volumes. To enable local Ollama, add `--profile local-llm` to the Compose command; this starts Ollama and downloads the configured `OLLAMA_MODEL`. The hosted provider remains the default unless changed in `.env.production`.

### 4. Open the chat page

Open [http://localhost:8000](http://localhost:8000). The page loads the configured providers and your indexed documents. If login is enabled, sign in first; see [Login](#login-optional). The app creates its data directory automatically.

### 5. Upload documents

Use **Upload** to add a PDF, DOCX, TXT, Markdown, PNG, JPG, or JPEG file. The app extracts the text, splits it into chunks, and indexes each chunk for semantic and keyword search. Uploads are indexed before the UI reports success; large PDFs and scans may take a while.

For scanned PDF pages and images, keep `OCR_ENABLED=true` and install `requirements-ocr.txt` when running with Python. OCR is included in the Docker image. PDF pages with fewer than `OCR_MIN_CHARS` characters are sent through OCR; the default threshold is 25 characters.

The document list appears below the upload control. Tick one or more documents to restrict a question to those files. If none are ticked, search uses all documents available to the current user.

### 6. Ask a question and check its sources

Choose a provider from the model selector. Leave the model field blank to use that provider's configured default, or enter a model name to override it for this question. Ask about the uploaded material. Answers stream into the chat and show numbered source references; expand **Sources** to see the file, page, and heading associated with each reference.

Follow-up questions include recent conversation history. The retrieval pipeline searches only the current user's documents, reranks the matches, and asks the model to answer from the retrieved passages. When evidence is too weak, the app may try one expanded query and then return an insufficient-information response.

### 7. Check the service and inspect the live graph

These endpoints are useful when the UI is unavailable or when you are integrating another client:

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Check that the app is running. |
| `GET /api/providers` | See provider configuration and defaults. |
| `POST /api/upload` | Upload a file as multipart form data using the `file` field. |
| `GET /api/documents` | List documents visible to the current user. |
| `POST /api/chat` | Get a complete answer as JSON. Accepts `message`, optional `history`, `provider`, `model`, and `sources`. |
| `POST /api/chat/stream` | Stream answer events using Server-Sent Events. Accepts the same fields as `/api/chat`. |
| `DELETE /api/documents/{name}` | Remove a document and its indexed chunks. |
| `GET /api/graph` | Get the live Mermaid graph generated from LangGraph. |

With Python, documents and indexes are stored under `data/`. With Docker Compose, they live in the `app_data` volume; the Ollama model and embedding cache use separate volumes. Back up `data/` or the Docker volumes if you need to preserve them.

### Tests and continuous integration

Run the full suite locally, including the scanned-document OCR tests:

```bash
python -m pip install -r requirements.txt -r requirements-ocr.txt
python -m pytest -q
```

GitHub Actions runs the same command on pushes, pull requests, and manual runs using Python 3.11. The tests use a
temporary data directory and do not need provider API keys or a live Ollama server.

### 8. Measure retrieval quality (optional)

After uploading the documents you want to evaluate, copy the example question file and replace its sample questions with questions based on your documents:

```powershell
Copy-Item evaluation\questions.example.json evaluation\questions.json
python -m evaluation.run_eval evaluation/questions.json
python -m evaluation.run_answer_eval evaluation/questions.json --provider gemini
```

The retrieval evaluation compares dense, BM25, hybrid, and hybrid-plus-reranking modes. The answer evaluation checks citations, source hits, refusals, and answer quality. See [Tune and verify with your own questions](#tune-and-verify-with-your-own-questions) for the question format and options. `evaluation/questions.json` is ignored by Git so private evaluation questions are not accidentally committed.

### Common first-run fixes

- **A provider says it is not configured:** add its API key to `.env`, restart the server, and select that provider in the UI.
- **Ollama has no model:** run `ollama pull llama3.2`, or wait for `ollama-init` to finish in Docker.
- **A scanned PDF has no useful text:** install the OCR requirements for a Python run, confirm `OCR_ENABLED=true`, and check the scan quality.
- **The answer says there is not enough information:** confirm the document appears in the list, clear any document filters, and check that the document contains the answer. The chatbot is designed to avoid guessing when retrieval finds weak evidence.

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
