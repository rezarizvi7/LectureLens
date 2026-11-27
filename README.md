# LectureLens

[![CI](https://github.com/rezarizvi7/LectureLens/actions/workflows/ci.yml/badge.svg)](https://github.com/rezarizvi7/LectureLens/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Bring every lecture into focus.** Turn a 90-minute recording into something you can
search like a document.

LectureLens is a local pipeline and web app for lecture and Zoom recordings. It produces a
**searchable, timestamped, speaker-labeled transcript** with **slide snapshots** and
**"exam moment" flags** for lines like *"make sure you know this, it will be on the
exam"*. Click any search result, slide or flag and the video jumps to that moment.

Everything runs on your machine. No recordings or transcripts leave your computer,
unless you turn on the optional AI filter for exam alerts.

> 📽️ **Demo GIF coming soon.**
<!-- TODO: record docs/demo.gif (library -> search -> click a result -> video jumps and the
     transcript follows playback), then replace the line above with:
     ![LectureLens demo](docs/demo.gif) -->

## Features

| | |
|---|---|
| 🎙️ **Transcription** | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) with word-level timestamps, voice-activity detection and hallucination-loop filtering. Picks CUDA float16 or CPU int8 automatically and falls back to CPU if CUDA/cuDNN is broken. |
| 🗣️ **Speakers** | On by default and **token-free**: [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) runs the pyannote segmentation-3.0 model plus a WeSpeaker voice model through ONNX Runtime. Speakers are assigned **per word** by maximum time overlap, so a student's question in the middle of a lecture gets its own label. Labels are ordered by talk time ("Lecturer", "Speaker 2", …) and can be renamed. Full [pyannote.audio](https://github.com/pyannote/pyannote-audio) is an optional backend. |
| 🔍 **Hybrid search** | Local `bge-small-en-v1.5` embeddings via [fastembed](https://github.com/qdrant/fastembed) (ONNX Runtime, no torch) plus BM25 full-text search in an embedded [LanceDB](https://lancedb.com), fused with **reciprocal rank fusion**. Semantic queries ("caching results to avoid recomputation") and exact terms ("knapsack") both work. |
| 🖼️ **Slide snapshots** | Streams frames at ~1 fps. SSIM against the **last saved** frame catches slow whiteboard drift. Debounce, a stability check (no mid-transition frames), perceptual-hash dedupe, and an optional crop that ignores the Zoom webcam tile. |
| 🚨 **Exam moments** | Configurable phrase rules with context and reasons, plus an optional AI pass (off by default) that removes false positives like "an *important* figure in history". |
| 🖥️ **Web app** | A library of lecture cards with live processing progress, a two-panel workspace (player + slide filmstrip on the left; a transcript that follows playback on the right), cross-lecture search with highlighted matches, light/dark themes, and keyboard shortcuts. Built on FastAPI and a hand-written frontend with no build step. |
| ⌨️ **CLI** | `lecturelens ingest`, `search`, `rename-speaker` and more, for scripting. |

## Architecture

```mermaid
flowchart LR
    V[recording<br/>mp4 / mkv / m4a] --> A[audio<br/>FFmpeg → 16 kHz mono WAV]
    A --> T[transcribe<br/>faster-whisper<br/>word timestamps + VAD]
    A --> D[speakers<br/>sherpa-onnx<br/>segmentation + embeddings]
    T --> M[merge<br/>word → speaker<br/>max overlap]
    D --> M
    M --> C[chunk<br/>45–90 s, sentence &<br/>speaker boundaries,<br/>15% overlap]
    C --> I[(index<br/>LanceDB<br/>vectors + FTS)]
    V --> S[slides<br/>OpenCV, SSIM vs last saved,<br/>pHash dedupe]
    C --> S
    M --> X[exam moments<br/>phrase rules<br/>+ optional AI filter]
    C --> X
    I --> Q{{hybrid search<br/>RRF}}
    Q --> API[FastAPI JSON API<br/>localhost only]
    S --> API
    X --> API
    API --> UI[web app<br/>HTML / CSS / JS]
    API -. jobs .-> P[[ingest subprocess<br/>progress.json]]
```

Each stage writes to `data/<video_id>/` (`audio.wav`, `transcript.json`, `diarization.json`,
`merged.json`, `chunks.json`, `frames/`, `slides.json`, `alerts.json`, `manifest.json`):

- **Cached and resumable.** A finished stage is skipped on the next run, and a crashed run resumes where it stopped.
- **Content-addressed.** `video_id` is a hash of the file, so re-running never duplicates data.
- **Self-invalidating.** Changing a stage's settings, or adding speaker detection later, re-runs exactly the affected stages. Stage order is tracked in `manifest.json`, not by file mtimes, so moving the data folder never triggers a re-transcription.
- **Memory-aware.** One model is loaded at a time and freed afterwards. Video frames are streamed, never loaded whole. The web server runs each ingest in a subprocess (Whisper never loads into the server) and streams video with HTTP Range requests, never reading a recording into RAM.

## Quick start

Prerequisites: [uv](https://docs.astral.sh/uv/) and [FFmpeg](https://ffmpeg.org/) on `PATH`.

```bash
# Windows: winget install --id astral-sh.uv -e ; winget install --id Gyan.FFmpeg -e
# macOS:   brew install uv ffmpeg
git clone https://github.com/rezarizvi7/LectureLens.git
cd LectureLens
uv sync                       # Python 3.11 + pinned deps (no torch needed)
uv run lecturelens ui         # opens http://127.0.0.1:8501 in your browser
```

**On Windows you can also just double-click `start-lecturelens.cmd`.** It checks for uv
and FFmpeg, installs everything on the first run, and opens the app.
See [GETTING_STARTED.md](GETTING_STARTED.md) for a no-experience-needed walkthrough.

```bash
uv run lecturelens ingest lecture.mp4          # process a recording from the CLI
uv run lecturelens search "what is on the exam"
```

The first run downloads the Whisper (~145 MB), embedding (~65 MB) and speaker (~33 MB)
models. After that everything works offline.

> **Repo in OneDrive or Dropbox?** Keep the virtualenv and data out of the synced folder:
> set `UV_PROJECT_ENVIRONMENT` (e.g. `C:/Users/you/.venvs/lecturelens`) in your shell profile
> and `LECTURELENS_DATA_DIR` in `.env`. The start script does the first part for you.

### The web app

| Screen | What it does |
|---|---|
| **Library** | Lecture cards with slide thumbnails, course tags, duration and counts. Drag a video onto the page (or add one by file path, for big files). Processing cards show a live progress bar ("Transcribing… 42%") and a Retry button if something fails. |
| **Lecture workspace** | Player and slide filmstrip on the left; the transcript on the right in a reading serif, with colored speaker pills and clickable timestamps. The playing line is highlighted and auto-scrolls (scrolling yourself pauses that, and a "Resume auto-scroll" button appears). Filter to exam moments or one speaker, find text, copy, or export (TXT, Markdown, SRT). Rename speakers and set a course tag in place. |
| **Search** | Ask in your own words across all lectures. Results are grouped by lecture, show a match strength instead of raw scores, and open the lecture at that exact moment. |

Keyboard: `/` search · `Space` play/pause · `J` / `L` back/forward 10 s.

### Optional extras

**pyannote backend for speakers** (heavier, needs a Hugging Face token):

```bash
uv sync --extra diarize
```

Accept the terms at <https://hf.co/pyannote/speaker-diarization-community-1>, put
`HF_TOKEN=hf_...` in `.env`, and set `diarize.backend: pyannote` in `config.yaml`.
LectureLens prints exactly which page to visit if the token or terms are missing.

**AI filter for exam moments** (Anthropic API, off by default):

```bash
uv sync --extra llm
```

Then add these lines to `.env`:

```bash
LECTURELENS_ALERTS__LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

Only the short context windows around flagged phrases are sent, never the whole
transcript. The AI can only *remove* alerts, and any API failure leaves the keyword-based
alerts unchanged.

## CLI

```text
lecturelens ui [--port 8501] [--no-open]
lecturelens ingest VIDEO [--force] [--diarize/--no-diarize] [--num-speakers N]
                         [--min-speakers N] [--max-speakers N] [--slides/--no-slides]
                         [--whisper-model tiny.en|base.en|small.en|...]
lecturelens search "QUERY" [--video ID] [-k N] [--json]
lecturelens speakers VIDEO_ID
lecturelens rename-speaker VIDEO_ID SPEAKER_00 "Professor"
lecturelens show-config
```

Video IDs can be shortened to any unique prefix, e.g. `f42b`. The web app's JSON API is
documented at `http://127.0.0.1:8501/api/docs` while it runs.

## Configuration

Every tunable lives in [`config.yaml`](config.yaml): models, chunk sizes, RRF `k`, SSIM
threshold, debounce, crop region, speaker clustering threshold, alert phrases, and more.
Override any key with an environment variable or `.env` entry:
`LECTURELENS_<SECTION>__<KEY>`, for example `LECTURELENS_TRANSCRIBE__MODEL=tiny.en` or
`LECTURELENS_SLIDES__CROP=[0,0,0.75,1]`.

## Hardware notes

Developed and tested on a deliberately modest laptop: **Intel i3-1005G1, 4 GB RAM, no GPU**.

Measured on the 78 s two-voice demo lecture (`scripts/make_demo.ps1`):

| Stage | Time | Notes |
|---|---|---|
| Audio extraction | 0.2 s | FFmpeg |
| Transcription, `base.en` int8 | 17 s total (≈ 8 s decode, the rest is model load) | Clean TTS speech. Real lectures with noise run slower. Budget roughly 10–20 min per lecture hour. |
| Speakers (sherpa-onnx) | 20 s (≈ 0.28× real time) | Budget roughly 15–20 min per lecture hour. `--no-diarize` skips it. |
| Slides | 0.6 s | 1 fps sampling at 320 px |
| Index | a few seconds | fastembed loads in ~2 s (sentence-transformers needed ~25 s to import torch here). |
| Search | under 1 s in the app | The model is pre-loaded when the app starts. |

| Your hardware | Suggested settings |
|---|---|
| ≤ 4 GB RAM, CPU | `base.en` (default) or `tiny.en`. |
| 8–16 GB RAM, CPU | `small.en`. |
| NVIDIA GPU | `medium.en` or `large-v3`. `device: auto` picks CUDA float16. If cuDNN is mismatched it falls back to CPU with a warning. |

## Development

```bash
uv sync --extra llm
uv run pytest                 # 132 tests; models are faked, nothing is downloaded
uv run ruff check . && uv run ruff format .
uv run pre-commit install     # ruff via uvx on every commit
```

Tests generate a tiny synthetic clip with FFmpeg (a tone plus three structurally
different "slides"). They cover word-level speaker merging, talk-time speaker ordering,
chunk bounds and overlap, RRF fusion, slide detection (drift, debounce, crop,
transitions, revisits), cache invalidation, every web API endpoint (including Range
requests, uploads and job progress), and Windows file-locking retries. On Windows,
`scripts/make_demo.ps1` builds a realistic 78-second demo lecture with two TTS voices.

## Limitations

- **Accuracy depends on audio quality.** Whisper `base.en` on a laptop mic in a big hall makes mistakes; for example, the demo turns "knapsack" into "NAFSAQ". A larger model helps, at the cost of speed.
- **Speaker detection is statistical.** Very short interjections ("yes?") can be merged into the lecturer, and two similar voices can be merged. If you know the count, `--num-speakers` helps; `diarize.cluster_threshold` tunes how eagerly voices are split.
- **English-first defaults.** The `.en` models and BGE embeddings are English. Multilingual Whisper models work but aren't tuned here.
- **Exam moments are heuristics.** Phrase rules miss implicit hints ("you'll want to remember this derivation") and over-match words like "important". The AI filter helps with the second problem, not the first.
- **Slide detection assumes slides change visibly.** Pure talking-head video produces few snapshots. Animated slide builds can produce several. Tune `ssim_threshold` and `min_gap_seconds`.
- **Browser codecs.** The player relies on the browser. H.264 MP4 (Zoom's default) plays everywhere, but some MKV/HEVC files may not. Processing and search still work.
- **Fonts.** Inter, Source Serif 4 and JetBrains Mono load from Google Fonts. Offline, the app falls back to system fonts. Icons ([Lucide](https://lucide.dev), ISC) are bundled.
- **Single-user and local.** No auth. The server binds to `127.0.0.1` only.

## License

[MIT](LICENSE). Bundled Lucide icons are ISC-licensed (`src/lecturelens/web/static/vendor/LUCIDE-LICENSE`).
