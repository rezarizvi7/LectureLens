# LectureLens

Turn long lecture and Zoom recordings into a searchable, speaker-labeled, timestamped index with slide snapshots and "exam alert" flags. Everything runs locally.

> Work in progress. Full setup, architecture diagram and demo come in a later milestone.

## Quick start (dev)

```bash
uv sync
uv run lecturelens --help
uv run pytest
```

Requires [uv](https://docs.astral.sh/uv/) and [FFmpeg](https://ffmpeg.org/) on `PATH`.
