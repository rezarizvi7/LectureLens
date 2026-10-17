"""Exam alerts: phrase/regex pass over the transcript, then an optional LLM filter."""

from __future__ import annotations

import logging
import re
from typing import Any

from lecturelens.config import AlertSettings

log = logging.getLogger(__name__)


def compile_phrase(phrase: str) -> re.Pattern[str]:
    """'on the exam' -> \\bon\\s+the\\s+exam\\b, case-insensitive."""
    parts = [re.escape(p) for p in phrase.lower().split()]
    return re.compile(r"\b" + r"\s+".join(parts) + r"\b", re.IGNORECASE)


def _word_index(words: list[dict[str, Any]]) -> tuple[str, list[int]]:
    """Join words into one lowercase string; map each char offset to its word index."""
    text_parts: list[str] = []
    owner: list[int] = []
    for i, w in enumerate(words):
        if i:
            text_parts.append(" ")
            owner.append(i)
        token = w["word"].lower()
        text_parts.append(token)
        owner.extend([i] * len(token))
    return "".join(text_parts), owner


def _context(words: list[dict[str, Any]], first: int, last: int, seconds: float) -> str:
    t0 = words[first]["start"] - seconds / 2
    t1 = words[last]["end"] + seconds / 2
    return " ".join(w["word"] for w in words if t0 <= w["start"] <= t1)


def find_phrase_alerts(words: list[dict[str, Any]], cfg: AlertSettings) -> list[dict[str, Any]]:
    if not words or not cfg.phrases:
        return []
    text, owner = _word_index(words)
    hits: list[dict[str, Any]] = []
    for phrase in cfg.phrases:
        for m in compile_phrase(phrase).finditer(text):
            first, last = owner[m.start()], owner[m.end() - 1]
            hits.append(
                {
                    "start": words[first]["start"],
                    "end": words[last]["end"],
                    "speaker": words[first].get("speaker"),
                    "phrases": [phrase],
                    "first": first,
                    "last": last,
                }
            )
    hits.sort(key=lambda h: h["start"])

    # Merge hits close together ("make sure you know ... it will be on the exam").
    merged: list[dict[str, Any]] = []
    for h in hits:
        if merged and h["start"] - merged[-1]["end"] <= cfg.merge_seconds:
            m = merged[-1]
            m["end"] = max(m["end"], h["end"])
            m["last"] = max(m["last"], h["last"])
            m["phrases"] += [p for p in h["phrases"] if p not in m["phrases"]]
        else:
            merged.append(dict(h))

    alerts = []
    for i, m in enumerate(merged):
        quoted = ", ".join(f'"{p}"' for p in m["phrases"])
        alerts.append(
            {
                "id": i,
                "start": m["start"],
                "end": m["end"],
                "speaker": m["speaker"],
                "phrases": m["phrases"],
                "reason": f"said {quoted}",
                "context": _context(words, m["first"], m["last"], cfg.context_seconds),
                "source": "phrase",
            }
        )
    return alerts


def link_chunks(alerts: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> None:
    from lecturelens.stages.slides import nearest_chunk

    for a in alerts:
        a["chunk_id"] = nearest_chunk(a["start"], chunks)


def detect(
    merged: dict[str, Any],
    chunks: list[dict[str, Any]],
    cfg: AlertSettings,
    api_key: str | None = None,
) -> dict[str, Any]:
    words = [w for u in merged["utterances"] for w in u["words"]]
    alerts = find_phrase_alerts(words, cfg)
    link_chunks(alerts, chunks)
    log.info("alerts: %d phrase matches", len(alerts))

    dismissed: list[dict[str, Any]] = []
    llm_used = None
    if cfg.llm_provider and alerts:
        from lecturelens import llm

        verdicts = llm.review_alerts(alerts, cfg, api_key=api_key)
        if verdicts is not None:
            llm_used = f"{cfg.llm_provider}:{cfg.llm_model}"
            kept = []
            for a in alerts:
                v = verdicts.get(a["id"])
                if v is None:
                    kept.append(a)  # no verdict -> keep (never silently lose an alert)
                    continue
                a["llm"] = v
                if v["exam_relevant"]:
                    a["reason"] = f"{a['reason']}; {v['reason']}"
                    kept.append(a)
                else:
                    dismissed.append(a)
            log.info("alerts: LLM kept %d, dismissed %d", len(kept), len(dismissed))
            alerts = kept

    return {"llm": llm_used, "alerts": alerts, "dismissed": dismissed}
