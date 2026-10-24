"""Display names for speaker labels.

Names you set (speakers.json) win. Otherwise sensible defaults are derived from talk
time: a speaker with most of the talking is "Lecturer", the others "Speaker 2", "Speaker 3"...
Labels are already ordered by talk time (SPEAKER_00 talks most), so the defaults and any
rename stay attached to the same person even after re-running diarization.
"""

from __future__ import annotations

from lecturelens.paths import VideoPaths, read_json, write_json_atomic

LECTURER_SHARE = 0.5  # share of total talk time that makes someone "the lecturer"


def default_names(talk_seconds: dict[str, float]) -> dict[str, str]:
    labels = sorted(talk_seconds, key=lambda s: (-talk_seconds[s], s))
    total = sum(talk_seconds.values())
    names: dict[str, str] = {}
    for i, label in enumerate(labels):
        if i == 0 and (
            len(labels) == 1 or (total and talk_seconds[label] / total > LECTURER_SHARE)
        ):
            names[label] = "Lecturer"
        else:
            names[label] = f"Speaker {i + 1}"
    return names


def user_names(paths: VideoPaths) -> dict[str, str]:
    if paths.speakers.exists():
        return read_json(paths.speakers)
    return {}


def load_names(paths: VideoPaths) -> dict[str, str]:
    """Display names: user renames on top of talk-time defaults."""
    defaults: dict[str, str] = {}
    if paths.merged.exists():
        merged = read_json(paths.merged)
        talk = merged.get("talk_seconds") or dict.fromkeys(merged.get("speakers", []), 0.0)
        defaults = default_names(talk)
    return {**defaults, **user_names(paths)}


def rename(paths: VideoPaths, label: str, name: str) -> dict[str, str]:
    names = user_names(paths)
    name = name.strip()
    if name and name != label:
        names[label] = name
    else:
        names.pop(label, None)  # empty name -> back to the default
    write_json_atomic(paths.speakers, names)
    return load_names(paths)


def display(label: str, names: dict[str, str]) -> str:
    return names.get(label, label)


def display_many(labels, names: dict[str, str]) -> list[str]:
    return [display(x, names) for x in labels]
