# LectureLens

[![CI](https://github.com/OWNER/LectureLens/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/LectureLens/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Turn a 90-minute lecture recording into something you can search like a document.**

LectureLens is a local pipeline for lecture and Zoom recordings. It produces a
**searchable, timestamped, speaker-labeled transcript** with **slide snapshots** and
**"exam alert" flags** for moments like *"make sure you know this, it will be on the
exam"*. Click any search result, slide or alert and the video jumps to that moment.

Everything runs on your machine. No recordings or transcripts leave your computer,
unless you turn on the optional LLM filter for exam alerts.

> 📽️ **Demo GIF coming soon.**
<!-- TODO: record docs/demo.gif (search -> click a result -> video jumps; slides tab; alerts tab),
     then replace the line above with: ![LectureLens demo](docs/demo.gif) -->


## Features

| | |
|---|---|
| 🎙️ **Transcription** | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) with word-level timestamps, voice-activity detection and hallucination-loop filtering. Picks CUDA float16 or CPU int8 automatically and falls back to CPU if CUDA/cuDNN is broken. |
| 🗣️ **Speakers** *(optional)* | [pyannote.audio](https://github.com/pyannote/pyannote-audio) diarization, merged **per word** by maximum time overlap, so a question in the middle of a segment is attributed correctly. Rename `SPEAKER_00` to "Professor" at any time. |
| 🔍 **Hybrid search** | Local `bge-small-en-v1.5` embeddings via [fastembed](https://github.com/qdrant/fastembed) (ONNX Runtime, no torch) plus BM25 full-text search in an embedded [LanceDB](https://lancedb.com), fused with **reciprocal rank fusion**. Semantic queries ("caching results to avoid recomputation") and exact terms ("knapsack") both work. |
| 🖼️ **Slide snapshots** | Streams frames at ~1 fps. SSIM against the **last saved** frame catches slow whiteboard drift. Debounce, a stability check (no mid-transition frames), perceptual-hash dedupe, and an optional crop that ignores the Zoom webcam tile. |
| 🚨 **Exam alerts** | Configurable phrase rules with context and reasons, plus an optional LLM pass (off by default) that removes false positives like "an *important* figure in history". |
| 🖥️ **UI and CLI** | A Streamlit app with a seekable player, colored transcript, slide gallery and alerts tab, and a Typer CLI for scripting. |

## Architecture

```mermaid
flowchart LR
    V[🎬 recording<br/>mp4 / mkv / m4a] --> A[audio<br/>FFmpeg → 16 kHz mono WAV]
    A --> T[transcribe<br/>faster-whisper<br/>word timestamps + VAD]
    A -. optional .-> D[diarize<br/>pyannote]
    T --> M[merge<br/>word → speaker<br/>max overlap]
    D -.-> M
    M --> C[chunk<br/>45–90 s, sentence &<br/>speaker boundaries,<br/>15% overlap]
    C --> I[(index<br/>LanceDB<br/>vectors + FTS)]
    V --> S[slides<br/>OpenCV, SSIM vs last saved,<br/>pHash dedupe]
    C --> S
    M --> X[exam alerts<br/>phrase rules<br/>+ optional LLM filter]
    C --> X
    I --> Q{{hybrid search<br/>RRF}}
    Q --> UI[Streamlit UI / CLI]
    S --> UI
    X --> UI
```

Each stage writes to `data/<video_id>/` (`audio.wav`, `transcript.json`, `diarization.json`,
`merged.json`, `chunks.json`, `frames/`, `slides.json`, `alerts.json`, `manifest.json`):

- **Cached and resumable.** A finished stage is skipped on the next run, and a crashed run resumes where it stopped.
- **Content-addressed.** `video_id` is a hash of the file, so re-running never duplicates data.
- **Self-invalidating.** Changing a stage's settings, or enabling diarization later, re-runs exactly the affected stages. Stage order is tracked in `manifest.json`, not by file mtimes, so moving the data folder never triggers a re-transcription.
- **Memory-aware.** One model is loaded at a time and freed afterwards. Video frames are streamed, never loaded whole. The UI runs ingest in a subprocess and streams video over a localhost Range server, because Streamlit's `st.video(path)` would read the whole file into RAM.

## Quick start

Prerequisites: [uv](https://docs.astral.sh/uv/) and [FFmpeg](https://ffmpeg.org/) on `PATH`.

```bash
# Windows: winget install --id astral-sh.uv -e ; winget install --id Gyan.FFmpeg -e
# macOS:   brew install uv ffmpeg
git clone https://github.com/OWNER/LectureLens.git
cd LectureLens
uv sync                       # Python 3.11 + pinned deps (no torch needed)
cp .env.example .env          # optional: data dir, tokens
```

**On Windows you can also just double-click `start-lecturelens.cmd`.** It checks for uv
and FFmpeg, installs everything on the first run, and opens the app in your browser.
See [GETTING_STARTED.md](GETTING_STARTED.md) for a no-experience-needed walkthrough.

```bash
uv run lecturelens ingest lecture.mp4          # process a recording
uv run lecturelens search "what is on the exam"
uv run lecturelens ui                          # web UI at http://localhost:8501
```

The first run downloads the Whisper (~145 MB) and embedding (~70 MB, quantized ONNX)
models. After that everything works offline.

> **Repo in OneDrive or Dropbox?** Keep the virtualenv and data out of the synced folder:
> set `UV_PROJECT_ENVIRONMENT` (e.g. `C:/Users/you/.venvs/lecturelens`) in your shell profile
> and `LECTURELENS_DATA_DIR` in `.env`.

### Optional extras

**Speaker labels** (pyannote, CPU torch):

```bash
uv sync --extra diarize
```

1. Accept the model terms at <https://hf.co/pyannote/speaker-diarization-community-1>.
2. Create a read token at <https://hf.co/settings/tokens>.
3. Add `HF_TOKEN=hf_...` to `.env`.
4. Run `uv run lecturelens ingest lecture.mp4 --diarize --min-speakers 1 --max-speakers 3`.

If the token or the terms are missing, LectureLens prints exactly which page to visit.

**LLM filter for exam alerts** (Anthropic API, off by default):

```bash
uv sync --extra llm
```

Then add these lines to `.env`:

```bash
LECTURELENS_ALERTS__LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

Only the short context windows around flagged phrases are sent, never the whole
transcript. The LLM can only *remove* alerts, and any API failure leaves the
keyword-based alerts unchanged.

## CLI

```text
lecturelens ingest VIDEO [--force] [--diarize/--no-diarize] [--num-speakers N]
                         [--min-speakers N] [--max-speakers N] [--slides/--no-slides]
                         [--whisper-model tiny.en|base.en|small.en|...]
lecturelens search "QUERY" [--video ID] [-k N] [--json]
lecturelens speakers VIDEO_ID
lecturelens rename-speaker VIDEO_ID SPEAKER_00 "Professor"
lecturelens ui [--port 8501]
lecturelens show-config
```

Video IDs can be shortened to any unique prefix, e.g. `f42b`.

## Configuration

Every tunable lives in [`config.yaml`](config.yaml): models, chunk sizes, RRF `k`, SSIM
threshold, debounce, crop region, alert phrases, and more. Override any key with an
environment variable or `.env` entry: `LECTURELENS_<SECTION>__<KEY>`, for example
`LECTURELENS_TRANSCRIBE__MODEL=tiny.en` or `LECTURELENS_SLIDES__CROP=[0,0,0.75,1]`.

## Hardware notes

Developed and tested on a deliberately modest laptop: **Intel i3-1005G1, 4 GB RAM, no GPU**.

Measured on the 78 s demo lecture (`scripts/make_demo.ps1`):

| Stage | Time | Notes |
|---|---|---|
| Audio extraction | 0.2 s | FFmpeg |
| Transcription, `base.en` int8 | 17 s total (≈ 8 s decode, the rest is model load) | Clean TTS speech. Real lectures with noise run slower. Budget roughly 10–20 min per lecture hour. |
| Slides | 0.6 s | 1 fps sampling at 320 px |
| Index | a few seconds (+ one-time model download) | fastembed loads in about 2 s. It replaced sentence-transformers, which took about 25 s just to import torch on this CPU. |
| Search (CLI, cold start) | 8 s end to end | Includes starting Python and opening the index. In the UI, searches after the first are near-instant. |
| Diarization | — | **Off by default.** On CPU it takes roughly 1–2× the audio length and 1–2 GB RAM. |

| Your hardware | Suggested settings |
|---|---|
| ≤ 4 GB RAM, CPU | `base.en` (default) or `tiny.en`. Diarization off or for short files only. |
| 8–16 GB RAM, CPU | `small.en`. Diarization is fine. |
| NVIDIA GPU | `medium.en` or `large-v3`. `device: auto` picks CUDA float16. If cuDNN is mismatched it falls back to CPU with a warning. |

## Development

```bash
uv sync --extra diarize --extra llm
uv run pytest                 # ~120 tests; models are faked, nothing is downloaded
uv run ruff check . && uv run ruff format .
uv run pre-commit install
```

Tests generate a tiny synthetic clip with FFmpeg (a tone plus three structurally
different "slides"). They cover word-level speaker merging, chunk bounds and overlap,
RRF fusion, slide detection (drift, debounce, crop, transitions, revisits), cache
invalidation, the Range media server, and a headless UI smoke test (Streamlit
`AppTest`). On Windows, `scripts/make_demo.ps1` builds a realistic 78-second demo
lecture with two TTS voices.

## Limitations

- **Accuracy depends on audio quality.** Whisper `base.en` on a laptop mic in a big hall makes mistakes; for example, the demo turns "knapsack" into "NAFSAQ". A larger model helps, at the cost of speed.
- **English-first defaults.** The `.en` models and BGE embeddings are English. Multilingual Whisper models work but aren't tuned here.
- **Diarization on CPU is slow,** and with one dominant lecturer it sometimes splits or merges speakers. Use the speaker-count hints.
- **Exam alerts are heuristics.** Phrase rules miss implicit hints ("you'll want to remember this derivation") and over-match words like "important". The LLM filter helps with the second problem, not the first.
- **Slide detection assumes slides change visibly.** Pure talking-head video produces few snapshots. Animated slide builds can produce several. Tune `ssim_threshold` and `min_gap_seconds`.
- **Browser codecs.** The UI player relies on the browser. H.264 MP4 (Zoom's default) plays everywhere, but some MKV/HEVC files may not. Processing still works.
- **Single-user and local.** No auth. The UI binds to `localhost` only.

## License

[MIT](LICENSE)
