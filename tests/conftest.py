"""Real Chroma + real SQLite FTS5 + real loaders. Only the embedding model and the LLM are faked,
so tests need no network, models or API keys."""
import hashlib
import re

import pytest

from app import auth, config
from app.rag import keyword, rerank, store

DIM = 256


class FakeEmbedding:
    """Deterministic bag-of-words hashing embedding: texts sharing words have high cosine similarity."""

    def __call__(self, input):
        out = []
        for text in input:
            v = [0.0] * DIM
            for w in keyword.tokens(text):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
            norm = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / norm for x in v])
        return out

    @staticmethod
    def name():
        return "fake-bow"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(cfg):
        return FakeEmbedding()

    def embed_query(self, input):
        return self(input)

    def is_legacy(self):
        return False

    def default_space(self):
        return "cosine"

    def supported_spaces(self):
        return ["cosine", "l2", "ip"]


@pytest.fixture
def kb(tmp_path, monkeypatch):
    for attr, sub in (("DATA_DIR", ""), ("DOCS_DIR", "documents"), ("CHROMA_DIR", "chroma"),
                      ("MODELS_DIR", "models"), ("FTS_PATH", "keyword.db")):
        monkeypatch.setattr(config, attr, tmp_path / sub if sub else tmp_path)
    (tmp_path / "documents").mkdir()
    monkeypatch.setattr(config, "RERANK", False)
    monkeypatch.setattr(config, "OCR_ENABLED", False)
    monkeypatch.setattr(config, "USERS_RAW", "")
    monkeypatch.setattr(rerank, "_model", None)
    auth._secret.cache_clear()
    store.reset()
    store.set_embedding_function(FakeEmbedding())
    yield tmp_path
    store.set_embedding_function(None)
    store.reset()
