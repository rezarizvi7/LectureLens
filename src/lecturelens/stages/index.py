"""Embed chunks and store them in an embedded LanceDB table with a full-text index."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lecturelens import embed
from lecturelens.config import IndexSettings

log = logging.getLogger(__name__)


class IndexSchemaError(RuntimeError):
    pass


def db_path(data_dir: Path, cfg: IndexSettings) -> Path:
    return data_dir / cfg.db_dirname


def connect(data_dir: Path, cfg: IndexSettings):
    import lancedb

    path = db_path(data_dir, cfg)
    path.mkdir(parents=True, exist_ok=True)
    return lancedb.connect(str(path))


def open_table(data_dir: Path, cfg: IndexSettings):
    """The chunks table, or None if nothing has been indexed yet."""
    if not db_path(data_dir, cfg).exists():
        return None
    db = connect(data_dir, cfg)
    if cfg.table not in db.list_tables().tables:
        return None
    return db.open_table(cfg.table)


def chunk_rows(video_id: str, chunks: list[dict[str, Any]], vectors) -> list[dict[str, Any]]:
    return [
        {
            "id": f"{video_id}:{c['chunk_id']}",
            "video_id": video_id,
            "chunk_id": int(c["chunk_id"]),
            "start": float(c["start"]),
            "end": float(c["end"]),
            "speakers": list(c["speakers"]),
            "text": c["text"],
            "vector": vec.tolist(),
        }
        for c, vec in zip(chunks, vectors, strict=True)
    ]


def build_fts_index(table) -> None:
    from lancedb.index import FTS

    table.create_index("text", config=FTS(), replace=True)


def index_video(
    video_id: str, chunks: list[dict[str, Any]], data_dir: Path, cfg: IndexSettings
) -> dict[str, Any]:
    """(Re)index one video: replace its rows, then rebuild the FTS index."""
    texts = [c["text"] for c in chunks]
    log.info("embedding %d chunks with %s", len(texts), cfg.embedding_model)
    vectors = embed.embed_documents(texts, cfg) if texts else []
    rows = chunk_rows(video_id, chunks, vectors)

    db = connect(data_dir, cfg)
    if cfg.table in db.list_tables().tables:
        table = db.open_table(cfg.table)
        dim = table.schema.field("vector").type.list_size
        if rows and dim != len(rows[0]["vector"]):
            raise IndexSchemaError(
                f"The index holds {dim}-d vectors but {cfg.embedding_model} produces "
                f"{len(rows[0]['vector'])}-d. The embedding model changed: delete "
                f"{db_path(data_dir, cfg)} and re-ingest with --force."
            )
        table.delete(f"video_id = '{video_id}'")
        if rows:
            table.add(rows)
    elif rows:
        table = db.create_table(cfg.table, data=rows)
    else:
        table = None

    if table is not None and table.count_rows() > 0:
        build_fts_index(table)
    return {
        "video_id": video_id,
        "rows": len(rows),
        "embedding_model": cfg.embedding_model,
        "indexed_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def remove_video(video_id: str, data_dir: Path, cfg: IndexSettings) -> None:
    table = open_table(data_dir, cfg)
    if table is not None:
        table.delete(f"video_id = '{video_id}'")
        if table.count_rows() > 0:
            build_fts_index(table)
