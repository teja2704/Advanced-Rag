import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import auth, config
from app.llm import LLMError, check_ready, providers
from app.rag import graph, ingest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    auth.users()  # fail at startup on a malformed USERS value
    try:
        ingest.ensure_index_synced()
    except Exception:
        log.exception("Keyword index sync failed (search still works in dense mode)")
    yield


app = FastAPI(title="Advanced RAG Chatbot", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []
    provider: str | None = None
    model: str | None = None
    sources: list[str] | None = None  # restrict search to these documents


class LoginRequest(BaseModel):
    username: str
    password: str


def _clean_history(history: list[dict]) -> list[dict]:
    return [{"role": m["role"], "content": str(m.get("content", ""))[:config.MAX_QUESTION_CHARS]}
            for m in history[-10:] if m.get("role") in {"user", "assistant"}]


def _validated(req: ChatRequest) -> ChatRequest:
    if not req.message.strip():
        raise HTTPException(400, "Empty message")
    if len(req.message) > config.MAX_QUESTION_CHARS:
        raise HTTPException(400, f"Message too long (max {config.MAX_QUESTION_CHARS} characters)")
    try:
        check_ready(req.provider, req.model)
    except LLMError as e:
        raise HTTPException(400, str(e))
    req.history = _clean_history(req.history)
    return req


# ------------------------------------------------------------------ auth
@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/me")
def me(request: Request):
    if not auth.users():
        return {"auth_required": False, "authenticated": True, "user": config.DEFAULT_OWNER}
    try:
        return {"auth_required": True, "authenticated": True, "user": auth.current_user(request)}
    except HTTPException:
        return {"auth_required": True, "authenticated": False, "user": None}


@app.post("/api/login")
def login(req: LoginRequest, request: Request, response: Response):
    if not auth.users():
        return {"user": config.DEFAULT_OWNER, "auth_required": False}
    key = f"{request.client.host if request.client else '?'}:{req.username.lower()}"
    auth.check_throttle(key)
    if not auth.authenticate(req.username, req.password):
        auth.record_failure(key)
        raise HTTPException(401, "Wrong username or password")
    auth.clear_failures(key)
    token = auth.make_token(req.username)
    response.set_cookie(auth.COOKIE, token, httponly=True, samesite="lax",
                        secure=config.COOKIE_SECURE, max_age=config.SESSION_HOURS * 3600)
    return {"user": req.username, "token": token}


@app.post("/api/logout")
def logout(response: Response):
    response.delete_cookie(auth.COOKIE)
    return {"ok": True}


# ------------------------------------------------------------------ chat
@app.get("/api/providers")
def list_providers(user: str = Depends(auth.current_user)):
    return {"default": config.DEFAULT_PROVIDER, "providers": providers.describe()}


@app.post("/api/chat")
def chat(req: ChatRequest, user: str = Depends(auth.current_user)):
    req = _validated(req)
    t0 = time.time()
    try:
        out = graph.run(req.message, req.history, req.provider, req.model, owner=user, doc_filter=req.sources)
    except LLMError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        log.exception("chat failed")
        raise HTTPException(500, f"{type(e).__name__}: {e}")
    log.info("chat user=%s provider=%s %.1fs sources=%d", user, req.provider, time.time() - t0, len(out["sources"]))
    return out


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest, user: str = Depends(auth.current_user)):
    req = _validated(req)

    def events():
        t0 = time.time()
        try:
            for ev in graph.stream(req.message, req.history, req.provider, req.model,
                                   owner=user, doc_filter=req.sources):
                yield f"data: {json.dumps(ev)}\n\n"
            log.info("stream user=%s provider=%s %.1fs", user, req.provider, time.time() - t0)
        except LLMError as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
        except Exception as e:
            log.exception("stream failed")
            yield f"data: {json.dumps({'type': 'error', 'message': f'{type(e).__name__}: {e}'})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ------------------------------------------------------------------ documents
def _safe_name(raw: str) -> str:
    name = re.sub(r"[^\w.\- ()]", "_", Path(raw or "").name).strip(". ")
    return name or "upload"


@app.post("/api/upload")
def upload(request: Request, file: UploadFile = File(...), user: str = Depends(auth.current_user)):
    name = _safe_name(file.filename)
    ext = Path(name).suffix.lower()
    if ext not in config.SUPPORTED_EXTENSIONS:
        raise HTTPException(400, f"Supported types: {', '.join(sorted(config.SUPPORTED_EXTENSIONS))}")
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    if int(request.headers.get("content-length", 0) or 0) > limit + 1024 * 1024:
        raise HTTPException(413, f"File too large (max {config.MAX_UPLOAD_MB} MB)")

    folder = ingest.owner_dir(user)
    tmp = folder / f".incoming-{uuid.uuid4().hex}{ext}"
    try:
        size = 0
        with open(tmp, "wb") as out:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"File too large (max {config.MAX_UPLOAD_MB} MB)")
                out.write(chunk)
        chunks = ingest.ingest_file(tmp, owner=user, name=name)
        tmp.replace(folder / name)  # keep the original file only once indexing succeeded
        return {"name": name, "chunks": chunks}
    except ingest.IngestError as e:
        raise HTTPException(422, str(e))
    except HTTPException:
        raise
    except Exception as e:
        log.exception("upload failed")
        raise HTTPException(500, f"Indexing failed: {e}")
    finally:
        tmp.unlink(missing_ok=True)


@app.get("/api/documents")
def documents(user: str = Depends(auth.current_user)):
    return ingest.list_documents(user)


@app.delete("/api/documents/{name}")
def delete(name: str, user: str = Depends(auth.current_user)):
    ingest.delete_document(name, owner=user)
    return {"deleted": name}


@app.get("/api/graph", response_class=PlainTextResponse)
def graph_diagram(user: str = Depends(auth.current_user)):
    """Mermaid source of the LangGraph pipeline (paste into mermaid.live)."""
    return graph.mermaid()


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
