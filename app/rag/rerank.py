"""Optional cross-encoder reranking (ONNX via fastembed; no PyTorch). Degrades gracefully."""
import logging

from app.config import MODELS_DIR, RERANKER_MODEL

log = logging.getLogger(__name__)
_model = None
_failed = False


def _load():
    global _model, _failed
    if _model is None and not _failed:
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            _model = TextCrossEncoder(model_name=RERANKER_MODEL, cache_dir=str(MODELS_DIR))
        except Exception as e:
            log.warning("Reranker unavailable (%s); falling back to fusion order.", e)
            _failed = True
    return _model


def rerank(query: str, hits: list[dict], k: int) -> tuple[list[dict], bool]:
    """Returns (top-k hits, whether the cross-encoder was actually used)."""
    model = _load()
    if model is None or len(hits) <= 1:
        return hits[:k], False
    try:
        scores = list(model.rerank(query, [h["_full"] for h in hits]))
    except Exception as e:
        log.warning("Reranking failed (%s)", e)
        return hits[:k], False
    for h, s in zip(hits, scores):
        h["rerank_score"] = round(float(s), 4)
    return sorted(hits, key=lambda h: -h["rerank_score"])[:k], True
