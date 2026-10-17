"""Local sentence-transformers embeddings (normalized, CPU by default)."""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

from lecturelens.config import IndexSettings

log = logging.getLogger(__name__)


def _load_embedder(model_name: str):
    """Isolated so tests can monkeypatch it (no downloads in CI)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


@lru_cache(maxsize=2)
def get_embedder(model_name: str):
    log.info("loading embedding model %s", model_name)
    return _load_embedder(model_name)


def embed_documents(texts: list[str], cfg: IndexSettings) -> np.ndarray:
    model = get_embedder(cfg.embedding_model)
    vecs = model.encode(
        texts,
        batch_size=cfg.batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(vecs, dtype=np.float32)


def embed_query(text: str, cfg: IndexSettings) -> np.ndarray:
    model = get_embedder(cfg.embedding_model)
    vec = model.encode(
        [text],
        prompt=cfg.query_prompt or None,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(vec, dtype=np.float32)[0]


def release() -> None:
    """Free the cached model (memory is tight on the target laptop)."""
    get_embedder.cache_clear()
