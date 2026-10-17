"""Chunk merged words into ~45-90 s passages for retrieval.

1. Sentences: split on terminal punctuation, speaker change, or a long pause.
   A single run-on sentence longer than max_seconds is cut at word boundaries.
2. Chunks: greedily add sentences; close once >= min_seconds; never exceed max_seconds.
3. Overlap: each chunk starts with the trailing sentences of the previous one, up to
   overlap_ratio of its duration, so an idea spanning a boundary is findable from both.
"""

from __future__ import annotations

import re
from typing import Any

from lecturelens.config import ChunkSettings

SENTENCE_END = re.compile(r"[.!?…]['\")\]]*$")


def _sentence(words: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "start": words[0]["start"],
        "end": words[-1]["end"],
        "speaker": words[0]["speaker"],
        "text": " ".join(w["word"] for w in words),
    }


def split_sentences(words: list[dict[str, Any]], cfg: ChunkSettings) -> list[dict[str, Any]]:
    sentences: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []
    for w in words:
        if cur:
            prev = cur[-1]
            boundary = (
                w["speaker"] != prev["speaker"]
                or w["start"] - prev["end"] > cfg.sentence_gap_seconds
                or w["end"] - cur[0]["start"] > cfg.max_seconds
            )
            if boundary:
                sentences.append(_sentence(cur))
                cur = []
        cur.append(w)
        if SENTENCE_END.search(w["word"]):
            sentences.append(_sentence(cur))
            cur = []
    if cur:
        sentences.append(_sentence(cur))
    return sentences


def _chunk(sentences: list[dict[str, Any]], idx: int) -> dict[str, Any]:
    speakers: list[str] = []
    for s in sentences:
        if s["speaker"] not in speakers:
            speakers.append(s["speaker"])
    return {
        "chunk_id": idx,
        "start": sentences[0]["start"],
        "end": sentences[-1]["end"],
        "speakers": speakers,
        "text": " ".join(s["text"] for s in sentences),
        "sentences": [
            {"start": s["start"], "end": s["end"], "speaker": s["speaker"], "text": s["text"]}
            for s in sentences
        ],
    }


def _overlap_tail(sentences: list[dict[str, Any]], ratio: float) -> list[dict[str, Any]]:
    """Trailing sentences totalling <= ratio of the chunk; never the whole chunk."""
    if ratio <= 0 or len(sentences) < 2:
        return []
    budget = (sentences[-1]["end"] - sentences[0]["start"]) * ratio
    tail: list[dict[str, Any]] = []
    for s in reversed(sentences[1:]):
        if (sentences[-1]["end"] - s["start"]) > budget:
            break
        tail.insert(0, s)
    return tail


def build_chunks(sentences: list[dict[str, Any]], cfg: ChunkSettings) -> list[dict[str, Any]]:
    groups: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    fresh = 0  # sentences in `cur` that are not overlap carried from the previous chunk

    for s in sentences:
        if fresh and s["end"] - cur[0]["start"] > cfg.max_seconds:
            groups.append(cur)
            cur = _overlap_tail(cur, cfg.overlap_ratio)
            fresh = 0
            # If the carried overlap plus this sentence would still be too long, drop overlap.
            if cur and s["end"] - cur[0]["start"] > cfg.max_seconds:
                cur = []
        cur.append(s)
        fresh += 1
        if cur[-1]["end"] - cur[0]["start"] >= cfg.min_seconds:
            groups.append(cur)
            cur = _overlap_tail(cur, cfg.overlap_ratio)
            fresh = 0

    if fresh:
        tail_short = cur[-1]["end"] - cur[0]["start"] < cfg.min_seconds / 2
        if groups and tail_short and cur[-1]["end"] - groups[-1][0]["start"] <= cfg.max_seconds:
            # Fold a short leftover into the previous chunk instead of leaving a stub.
            groups[-1] = groups[-1] + cur[-fresh:]
        else:
            groups.append(cur)

    return [_chunk(g, i) for i, g in enumerate(groups)]


def chunk(merged: dict[str, Any], cfg: ChunkSettings) -> dict[str, Any]:
    words = [w for u in merged["utterances"] for w in u["words"]]
    sentences = split_sentences(words, cfg)
    chunks = build_chunks(sentences, cfg)
    return {"settings": cfg.model_dump(), "sentences": len(sentences), "chunks": chunks}
