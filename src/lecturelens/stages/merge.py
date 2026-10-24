"""Merge Whisper words with diarization turns: each WORD gets a speaker."""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_SPEAKER = "SPEAKER_00"


def assign_speakers(
    words: list[dict[str, Any]], turns: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Give each word the speaker whose turn overlaps it most.

    Words that overlap no turn (they fall in a gap) take the nearest turn.
    With no turns at all, everything is DEFAULT_SPEAKER.
    """
    if not turns:
        return [{**w, "speaker": DEFAULT_SPEAKER} for w in words]

    starts = np.array([t["start"] for t in turns], dtype=np.float64)
    ends = np.array([t["end"] for t in turns], dtype=np.float64)
    labels = [t["speaker"] for t in turns]

    out = []
    for w in words:
        ws, we = float(w["start"]), float(w["end"])
        overlap = np.minimum(ends, we) - np.maximum(starts, ws)
        best = int(np.argmax(overlap))
        if overlap[best] <= 0:
            # Gap: distance from the word to each turn (0 if touching).
            gap = np.maximum(starts - we, ws - ends)
            best = int(np.argmin(gap))
        out.append({**w, "speaker": labels[best]})
    return out


def group_utterances(words: list[dict[str, Any]], seg_ids: list[int]) -> list[dict[str, Any]]:
    """Split Whisper segments wherever the speaker changes."""
    utterances: list[dict[str, Any]] = []
    for w, seg_id in zip(words, seg_ids, strict=True):
        cur = utterances[-1] if utterances else None
        if cur is None or cur["speaker"] != w["speaker"] or cur["segment_id"] != seg_id:
            cur = {"segment_id": seg_id, "speaker": w["speaker"], "start": w["start"], "words": []}
            utterances.append(cur)
        cur["words"].append(w)
        cur["end"] = w["end"]
    for u in utterances:
        u["text"] = " ".join(x["word"] for x in u["words"])
    return utterances


def merge(transcript: dict[str, Any], diarization: dict[str, Any] | None) -> dict[str, Any]:
    words: list[dict[str, Any]] = []
    seg_ids: list[int] = []
    for seg in transcript["segments"]:
        for w in seg["words"]:
            words.append({"start": w["start"], "end": w["end"], "word": w["word"]})
            seg_ids.append(seg["id"])

    turns = diarization["turns"] if diarization else []
    labeled = assign_speakers(words, turns)
    utterances = group_utterances(labeled, seg_ids)
    speakers = sorted({w["speaker"] for w in labeled}) or [DEFAULT_SPEAKER]
    talk: dict[str, float] = dict.fromkeys(speakers, 0.0)
    for u in utterances:
        talk[u["speaker"]] += u["end"] - u["start"]
    return {
        "diarized": diarization is not None,
        "duration": transcript.get("duration"),
        "speakers": speakers,
        "talk_seconds": {k: round(v, 2) for k, v in talk.items()},
        "utterances": utterances,
    }
