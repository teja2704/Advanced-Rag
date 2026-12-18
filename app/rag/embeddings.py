"""Optional multilingual / custom embeddings via fastembed (set EMBEDDING_MODEL in .env).
Example: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (50+ languages, no query prefixes needed).
Changing the model uses a separate Chroma collection: re-ingest with `python -m app.rag.ingest --all`."""
from app import config

_ef = None


def get():
    global _ef
    if _ef is None:
        from chromadb import EmbeddingFunction
        from fastembed import TextEmbedding

        class FastEmbedEF(EmbeddingFunction):
            def __init__(self):
                self.model = TextEmbedding(model_name=config.EMBEDDING_MODEL,
                                           cache_dir=str(config.MODELS_DIR))

            def __call__(self, input):
                return [[float(x) for x in v] for v in self.model.embed(list(input))]

            @staticmethod
            def name() -> str:
                return "fastembed"

            def get_config(self) -> dict:
                return {"model": config.EMBEDDING_MODEL}

            @staticmethod
            def build_from_config(cfg: dict):
                return FastEmbedEF()

        _ef = FastEmbedEF()
    return _ef
