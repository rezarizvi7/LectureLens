"""Local text embeddings with fastembed (ONNX Runtime, no torch).

Normalized vectors; the BGE query instruction is prepended to queries only.
"""

from __future__ import annotations

import logging
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from lecturelens.config import IndexSettings

log = logging.getLogger(__name__)

# fastembed's default cache is in the system temp dir, which Windows cleanup can wipe.
CACHE_DIR = Path.home() / ".cache" / "lecturelens" / "fastembed"


def _load_embedder(model_name: str):
    """Isolated so tests can monkeypatch it (no downloads in CI)."""
    from fastembed import TextEmbedding

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return TextEmbedding(model_name=model_name, cache_dir=str(CACHE_DIR))


_load_lock = threading.Lock()


@lru_cache(maxsize=2)
def _cached_embedder(model_name: str):
    log.info("loading embedding model %s", model_name)
    return _load_embedder(model_name)


def get_embedder(model_name: str):
    # The lock stops a UI pre-warm thread and a search from loading the model twice.
    with _load_lock:
        return _cached_embedder(model_name)


get_embedder.cache_clear = _cached_embedder.cache_clear  # type: ignore[attr-defined]


def _embed(texts: list[str], cfg: IndexSettings) -> np.ndarray:
    model = get_embedder(cfg.embedding_model)
    return np.asarray(list(model.embed(texts, batch_size=cfg.batch_size)), dtype=np.float32)


def embed_documents(texts: list[str], cfg: IndexSettings) -> np.ndarray:
    return _embed(texts, cfg)


def embed_query(text: str, cfg: IndexSettings) -> np.ndarray:
    return _embed([f"{cfg.query_prompt}{text}"], cfg)[0]


def release() -> None:
    """Free the cached model (memory is tight on the target laptop)."""
    get_embedder.cache_clear()
