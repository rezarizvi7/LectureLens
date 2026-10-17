"""Display names for speaker labels (speakers.json). Applied at display time, so renames
take effect instantly without re-running any stage."""

from __future__ import annotations

from lecturelens.paths import VideoPaths, read_json, write_json_atomic


def load_names(paths: VideoPaths) -> dict[str, str]:
    if paths.speakers.exists():
        return read_json(paths.speakers)
    return {}


def rename(paths: VideoPaths, label: str, name: str) -> dict[str, str]:
    names = load_names(paths)
    name = name.strip()
    if name and name != label:
        names[label] = name
    else:
        names.pop(label, None)
    write_json_atomic(paths.speakers, names)
    return names


def display(label: str, names: dict[str, str]) -> str:
    return names.get(label, label)


def display_many(labels, names: dict[str, str]) -> list[str]:
    return [display(x, names) for x in labels]
