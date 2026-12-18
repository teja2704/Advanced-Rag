import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
DOCS_DIR = DATA_DIR / "documents"
CHROMA_DIR = DATA_DIR / "chroma"
MODELS_DIR = DATA_DIR / "models"
FTS_PATH = DATA_DIR / "keyword.db"
DEFAULT_OWNER = "default"  # the single user when login is not configured

# Ingestion
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".png", ".jpg", ".jpeg"}
OCR_ENABLED = _bool("OCR_ENABLED", True)
OCR_MIN_CHARS = int(os.getenv("OCR_MIN_CHARS", "25"))  # PDF pages with less text than this get OCR'd
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "").strip()  # "" = Chroma default (English MiniLM)

# Retrieval
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")  # dense | bm25 | hybrid
CANDIDATES = int(os.getenv("CANDIDATES", "20"))          # fetched before reranking
TOP_K = int(os.getenv("TOP_K", "5"))                     # sent to the LLM
RERANK = _bool("RERANK", True)
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
MIN_DENSE_SCORE = float(os.getenv("MIN_DENSE_SCORE", "0.25"))  # cosine similarity floor
MIN_BM25_SCORE = float(os.getenv("MIN_BM25_SCORE", "0.3"))     # keyword-only evidence floor
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "1"))               # query-expansion retries
SMALL_KB_CHUNKS = int(os.getenv("SMALL_KB_CHUNKS", "10"))      # below this, BM25 weights are unreliable

# LLM
# Keep the original project's LLM_PROVIDER setting working for existing .env files.
# DEFAULT_PROVIDER takes precedence for new installations.
DEFAULT_PROVIDER = os.getenv("DEFAULT_PROVIDER") or os.getenv("LLM_PROVIDER", "ollama")
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "4000"))

# Auth (leave USERS empty for single-user mode with no login)
USERS_RAW = os.getenv("USERS", "")            # "alice:password,bob:pbkdf2:..."
SECRET_KEY = os.getenv("SECRET_KEY", "")      # blank = generated once and stored in DATA_DIR/.secret
ALLOW_PLAINTEXT_PASSWORDS = _bool("ALLOW_PLAINTEXT_PASSWORDS", False)  # quick local trials only
SESSION_HOURS = int(os.getenv("SESSION_HOURS", "12"))
COOKIE_SECURE = _bool("COOKIE_SECURE", False)  # set true when served over HTTPS

# MCP server acts as this user
MCP_USER = os.getenv("MCP_USER", DEFAULT_OWNER)


def validate() -> None:
    if CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
    if RETRIEVAL_MODE not in {"dense", "bm25", "hybrid"}:
        raise ValueError("RETRIEVAL_MODE must be dense, bm25 or hybrid")
    if TOP_K < 1 or CANDIDATES < TOP_K:
        raise ValueError("Need 1 <= TOP_K <= CANDIDATES")


validate()
for _d in (DOCS_DIR, CHROMA_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
