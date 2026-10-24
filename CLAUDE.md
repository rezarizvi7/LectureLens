# LectureLens — notes for Claude

## Goal
A local pipeline that turns long lecture or Zoom recordings into a searchable, speaker-labeled, timestamped index with slide snapshots and "exam alert" flags. It's a portfolio project, so keep it clean, tested and well documented.

## Target hardware (owner's laptop)
Windows 11, i3-1005G1 (2C/4T), **3.7 GB RAM, CPU-only**. The defaults have to run here:
- Whisper `base.en` int8 (`tiny.en` fallback). Diarization is **off by default** (`--diarize`).
- Load one model at a time and free it before the next stage. Stream frames. The Streamlit UI runs ingest in a subprocess.
- Embeddings use fastembed (ONNX, ~2 s import), NOT sentence-transformers: torch alone took ~25 s to import here. torch is only in the `diarize` extra.
- The Claude app's Terminal panel is NOT virtualized, but Claude's own Bash/PowerShell tools are. The owner's terminal can't see AppData files Claude writes, including uv's Python installs.
- Start the app: double-click `start-lecturelens.cmd` (sets UV_PROJECT_ENVIRONMENT, checks uv/ffmpeg, syncs, opens the browser).

## Commands
The repo sits in OneDrive, so the venv and data live outside it. Don't put them under %LOCALAPPDATA%: the Claude desktop app is MSIX-packaged, so its AppData writes are virtualized into `AppData\Local\Packages\Claude_*\LocalCache` and the owner's own terminal can't see them.
```powershell
$env:UV_PROJECT_ENVIRONMENT = "C:\Users\jungl\.venvs\lecturelens"   # data dir comes from .env
uv sync --extra diarize --extra llm   # everything (base install: plain `uv sync`)
uv run pytest                         # tests (no model downloads)
uv run ruff check . ; uv run ruff format .
uv run lecturelens ingest <video>
uv run lecturelens search "query"
uv run lecturelens ui                 # web UI on http://localhost:8501
uv run lecturelens show-config
```
If tools are missing from PATH in a fresh shell, refresh it with
`$env:Path = [Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User')`.

## Conventions
- Python 3.11, src layout (`src/lecturelens`), dependencies pinned with `==` in pyproject.toml.
- All tunables go in `config.yaml` and `config.py` (pydantic-settings). No magic numbers in code. Env override: `LECTURELENS_<SECTION>__<KEY>`.
- Precedence: kwargs > env > .env > config.yaml > defaults. Empty env values are ignored. `HF_TOKEN` and `ANTHROPIC_API_KEY` are read from env/.env and never logged.
- Use `logging`, never print (ruff T20 enforces this). Use `logging_setup.make_progress()` for long stages.
- Staleness: each completed stage gets a monotonic `seq` in manifest.json. `run_stage(after=["chunk", ...])` reruns a stage when an upstream stage has a higher seq, so enabling diarization later rebuilds merge and everything after it. File mtimes are deliberately NOT used, because copying the data folder would trigger re-transcription.
- Stage fingerprints: `run_stage(fingerprint=...)` stores a hash of the stage's settings, so a changed config reruns that stage and, through seq, everything downstream.
- The UI never passes file paths to `st.video`, which would read the whole file into RAM. `mediaserver.py` serves registered files from 127.0.0.1 with HTTP Range support.
- Streamlit: never assign a widget's session_state key after the widget is drawn. Queue the work in a callback and apply it at the start of the next run (see `queue_ingest` / `select_video`).
- The LLM can only REMOVE alerts. Any LLM failure keeps the phrase-based alerts unchanged.
- Speaker display names live in speakers.json and are applied at display time, never baked into outputs.
- Each stage writes to `<data_dir>/<video_id>/`. video_id = hash of the file contents.
- Model calls sit behind small functions (`_load_model`, `_load_pipeline`, `_load_embedder`, `_make_client`) so tests can monkeypatch them. CI runs with `HF_HUB_OFFLINE=1` and never downloads models.
- Small diffs. Run ruff and pytest before every commit, and commit once per milestone.
- If something fails twice, stop and give the owner the error with two options.
- No LangChain or LlamaIndex unless a milestone clearly needs one. Explain why first.
- Edit files containing Windows paths with the Edit/Write tools. `sed` and shell heredocs on this machine mangle backslashes.

## Demo / manual testing
Data dir: `C:\Users\jungl\LectureLensData`. `recordings\demo_lecture.mp4` there is a 78 s synthetic lecture (Windows SAPI voices David and Zira, three text slides), and `recordings\week2_graphs.mp4` is a short second clip. Rebuild the demo with:
`powershell -ExecutionPolicy Bypass -File scripts\make_demo.ps1 -OutDir C:\Users\jungl\LectureLensData\recordings`

## Never commit
Recordings, `data/`, model weights, `.env`, `*.wav`, `lancedb/`, `.claude/`.

## Verified library APIs (check the installed version before using an API)
| Package | Version | Notes |
|---|---|---|
| pydantic-settings | 2.15.0 | `YamlConfigSettingsSource(settings_cls)` reads `model_config["yaml_file"]`; custom order is set in `settings_customise_sources`. |
| typer | 0.27.3 | `Annotated[..., typer.Option(...)]` style; `typer.testing.CliRunner`. |
| rich | 15.0.0 | `RichHandler`, `Progress`. |
| faster-whisper | 1.2.1 | `WhisperModel(name, device, compute_type, cpu_threads)`. `.transcribe(path, language, beam_size, word_timestamps, vad_filter, vad_parameters=dict, condition_on_previous_text)` returns a lazy generator plus info. `Segment`/`Word` are dataclasses. A word piece without a leading space continues the previous word. |
| ctranslate2 | 4.8.3 | `get_cuda_device_count()` is used for device=auto. |
| pyannote.audio | 4.0.7 (extra) | `Pipeline.from_pretrained(id, token=)` may return None. `pipeline({"waveform": (1,n) tensor, "sample_rate": sr}, num_speakers/min_speakers/max_speakers, hook=ProgressHook())` returns a `DiarizeOutput` with `.exclusive_speaker_diarization` (Annotation). The default model is `pyannote/speaker-diarization-community-1`. Gated repos raise `huggingface_hub.errors.HfHubHTTPError`. Pass a waveform dict so torchcodec (which needs FFmpeg shared DLLs) is never used. |
| torch | 2.14.1+cpu (extra) | Only in the `diarize` extra, from the pytorch-cpu index via `[tool.uv.sources]`, pinned with torchaudio 2.11.0. Base installs and CI have no torch. |
| lancedb | 0.40.0 | `lancedb.connect(dir)`, `db.list_tables().tables`, `db.create_table(name, data=rows)`, `tbl.delete(where)`, `tbl.add(rows)`. FTS: `tbl.create_index("text", config=lancedb.index.FTS(), replace=True)` (`create_fts_index` is DEPRECATED). Rebuild FTS after adds. Search: `tbl.search(vec, query_type="vector")` returns `_distance`; `tbl.search(str, query_type="fts")` returns `_score`; `.where(sql, prefilter=True).limit(n).to_list()`. |
| opencv-python-headless | 5.0.0.93 | OpenCV **5**. `VideoCapture(path)`; `grab()` then `get(CAP_PROP_POS_MSEC)` gives the grabbed frame's PTS; `retrieve()` decodes it. Audio-only files report `isOpened() == False`. Use `imencode` + `write_bytes`, since `imwrite` fails on non-ASCII Windows paths. SSIM and pHash are implemented in-house (no scikit-image/imagehash); SSIM matches skimage within 0.002. |
| anthropic | 1.15.0 (extra) | Built on `httpx2`. `client.beta.messages.create(model, max_tokens, betas=["server-side-fallback-2026-07-01"], fallbacks="default", output_config={"effort": "low", "format": {"type": "json_schema", "schema": ...}})`. Check `stop_reason == "refusal"` before reading content. Default model `claude-opus-5-5` (configurable). Errors: `AuthenticationError`, `PermissionDeniedError`, `NotFoundError`, `RateLimitError`, `APIStatusError`, `APIConnectionError`. |
| streamlit | 1.66.0 | `st.video(url, start_time=int, autoplay=)`. A str path is read fully into memory (`memory_media_file_storage._read_file`), so pass a URL. `st.image(..., width="stretch")` (`use_container_width` is deprecated). `st.button(type="tertiary", width=)`. Markdown badges `:red-badge[...]`. `streamlit.testing.v1.AppTest` is used for headless UI tests. Keep `fileWatcherType = "none"`: the watcher trips over transformers' lazy torchvision import. |
| fastembed | 0.9.0 | `TextEmbedding(model_name, cache_dir=)`; `.embed(texts, batch_size=)` yields normalized numpy vectors (bge-small is the quantized `Qdrant/bge-small-en-v1.5-onnx-Q`, 384-d). `query_embed` does NOT add the BGE instruction, so we prepend `index.query_prompt` ourselves. The default cache is in %TEMP%, so we use `~/.cache/lecturelens/fastembed`. The index fingerprint includes "fastembed", so the backend change re-embedded old lectures. |

## Known pitfalls (handle proactively)
- CUDA/cuDNN mismatch with the faster-whisper (CTranslate2) backend: detect it, fall back to CPU, and log a warning.
- pyannote 401 or gated-model errors: print the exact HF model pages to accept. Resolve torch conflicts in pyproject and never silently downgrade.
- Diarization is slow on CPU: show an ETA and allow skipping it.
- Whisper hallucinates on silence or music: keep VAD on and drop repeated identical segments.
- Timestamp drift: derive times from the extracted WAV. Put FFmpeg `-ss` before `-i` for fast seeks.
- VFR Zoom recordings: take timestamps from `CAP_PROP_POS_MSEC`, not frame_index/fps.
- Never load a whole video into memory.
- Windows: ffmpeg comes from winget (`Gyan.FFmpeg`). Open a new shell after installing.

## Milestones
- [x] M1 Scaffold
- [x] M2 Audio extraction
- [x] M3 Transcription
- [x] M4 Diarization + word-level merge
- [x] M5 Chunking
- [x] M6 Index + hybrid search (RRF)
- [x] M7 Slide snapshots
- [x] M8 Exam alerts
- [x] M9 Streamlit UI
- [x] M10 Polish (README, LICENSE, CI)
