"""LectureLens Streamlit UI. Run with `lecturelens ui`."""

from __future__ import annotations

import html
import os
import re
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path

import streamlit as st

from lecturelens import speakers as spk
from lecturelens.config import Settings, load_settings
from lecturelens.library import VideoInfo, library, paginate, speaker_color
from lecturelens.mediaserver import MediaServer, copy_upload
from lecturelens.timefmt import hms

VIDEO_TYPES = ["mp4", "mkv", "mov", "webm", "m4a", "mp3", "wav"]
WHISPER_MODELS = ["tiny.en", "base.en", "small.en", "medium.en"]
TRANSCRIPT_PAGE = 40
VIDEO_ID_LINE = re.compile(r"^[0-9a-f]{16}$")
MD_SPECIAL = re.compile(r"([\\`*_{}\[\]<>()#+\-.!|$~])")

st.set_page_config(page_title="LectureLens", page_icon="🔎", layout="wide")


# --- shared resources ---------------------------------------------------------------


def get_settings() -> Settings:
    # Not cached: re-read each run (milliseconds) so edits to .env/config.yaml apply.
    return load_settings()


@st.cache_resource
def media_server() -> MediaServer:
    return MediaServer()


@st.cache_resource
def prewarm_search(model_name: str) -> bool:
    """Load the embedding model in the background so the first search is fast."""
    from lecturelens import embed

    threading.Thread(target=embed.get_embedder, args=(model_name,), daemon=True).start()
    return True


def md(text: str) -> str:
    """Escape user/transcript text for st.markdown."""
    return MD_SPECIAL.sub(r"\\\1", text)


def seek(video_id: str, t: float) -> None:
    st.session_state.video_id = video_id
    st.session_state.seek_t = max(float(t), 0.0)
    st.session_state.autoplay = True


def jump_button(video_id: str, t: float, key: str, label: str | None = None) -> None:
    st.button(
        label or f"▶ {hms(t)}",
        key=key,
        on_click=seek,
        args=(video_id, t),
        type="tertiary",
        help="Play from here",
    )


# --- ingest (runs the CLI in a subprocess so the UI never holds Whisper in memory) ------


def run_ingest(path: Path, opts: dict, settings: Settings) -> str | None:
    cmd = [
        sys.executable, "-m", "lecturelens", "ingest", str(path),
        "--diarize" if opts["diarize"] else "--no-diarize",
        "--slides" if opts["slides"] else "--no-slides",
        "--whisper-model", opts["model"],
    ] + (["--force"] if opts["force"] else [])  # fmt: skip
    env = {
        **os.environ,
        "LECTURELENS_DATA_DIR": str(Path(settings.data_dir).resolve()),
        "COLUMNS": "140",
        "NO_COLOR": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    video_id = None
    lines: deque[str] = deque(maxlen=12)
    with st.status(f"Processing {path.name} ...", expanded=True) as status:
        log_box = st.empty()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        for line in proc.stdout:
            line = line.rstrip()
            if VIDEO_ID_LINE.match(line):
                video_id = line
            elif line:
                lines.append(line)
                log_box.code("\n".join(lines), language=None)
        code = proc.wait()
        if code == 0 and video_id:
            status.update(label=f"Done: {path.name}", state="complete", expanded=False)
        else:
            status.update(label=f"Failed: {path.name} (exit {code})", state="error")
            video_id = None
    return video_id


def sidebar(settings: Settings, videos: list[VideoInfo]) -> None:
    with st.sidebar:
        st.title("🔎 LectureLens")
        if videos:
            ids = [v.video_id for v in videos]
            by_id = {v.video_id: v for v in videos}
            if st.session_state.get("video_id") not in by_id:
                st.session_state.video_id = ids[0]
            st.selectbox(
                "Lecture",
                ids,
                key="video_id",
                format_func=lambda i: by_id[i].label,
                on_change=lambda: st.session_state.update(seek_t=0.0, autoplay=False),
            )

        with st.expander("➕ Add a recording", expanded=not videos):
            source = st.radio(
                "Source",
                ["Path on disk", "Upload"],
                horizontal=True,
                help="Use 'Path on disk' for big files: uploads are held in memory.",
            )
            path: Path | None = None
            up = None
            if source == "Upload":
                up = st.file_uploader("Recording", type=VIDEO_TYPES)
                if up is not None:
                    path = Path(settings.data_dir) / "uploads" / Path(up.name).name
            else:
                raw = st.text_input("Full path", placeholder=r"C:\Lectures\week3.mp4")
                if raw.strip():
                    path = Path(raw.strip().strip('"'))

            opts = {
                "model": st.selectbox(
                    "Whisper model",
                    WHISPER_MODELS,
                    index=WHISPER_MODELS.index(settings.transcribe.model)
                    if settings.transcribe.model in WHISPER_MODELS
                    else 1,
                    help="tiny.en is fastest; base.en is the default for 4 GB RAM laptops.",
                ),
                "diarize": st.toggle(
                    "Speaker labels (slow on CPU)",
                    value=settings.diarize.enabled,
                    help="Needs the diarize extra and HF_TOKEN in .env.",
                ),
                "slides": st.toggle("Slide snapshots", value=settings.slides.enabled),
                "force": st.toggle("Re-run all stages", value=False),
            }
            st.button(
                "Process",
                type="primary",
                disabled=path is None,
                width="stretch",
                on_click=queue_ingest,
                args=(path, opts, up if source == "Upload" else None),
            )
            if err := st.session_state.pop("ingest_error", None):
                st.error(err)

        st.caption(f"Data: `{settings.data_dir}`")


def queue_ingest(path: Path, opts: dict, upload) -> None:
    """Button callback: runs before the next script run, so it may touch widget state."""
    if upload is not None:
        copy_upload(upload, path)
    if not path.exists():
        st.session_state.ingest_error = f"File not found: {path}"
        return
    st.session_state.pending_ingest = {"path": str(path), "opts": opts}


def process_pending(settings: Settings) -> None:
    """Run a queued ingest in the main area (wide live log), then select the new lecture."""
    job = st.session_state.pop("pending_ingest", None)
    if job is None:
        return
    vid = run_ingest(Path(job["path"]), job["opts"], settings)
    if vid:
        st.session_state.select_video = vid  # applied before widgets exist on the next run
        st.rerun()


# --- tabs ---------------------------------------------------------------------------------


def tab_search(settings: Settings, info: VideoInfo, by_id: dict[str, VideoInfo]) -> None:
    from lecturelens.search import search

    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    query = c1.text_input("Search", key="query", placeholder="e.g. what is on the exam?")
    scope = c2.radio("Scope", ["This lecture", "All"], horizontal=True, label_visibility="hidden")
    if not query.strip():
        st.caption("Semantic + keyword search over the transcript. Click a time to jump.")
        return
    video_id = info.video_id if scope == "This lecture" else None
    with st.spinner("Searching ..."):
        results = search(query, settings, video_id=video_id)
    if not results:
        st.info("No results.")
        return
    for i, r in enumerate(results):
        with st.container(border=True):
            c1, c2 = st.columns([1, 6])
            with c1:
                jump_button(r.video_id, r.start, key=f"s{i}")
                st.caption(f"score {r.score:.3f}")
            with c2:
                where = (
                    "" if r.video_id == info.video_id else f"**{md(by_id[r.video_id].name)}** · "
                )
                st.markdown(f"{where}{md(', '.join(r.speakers))} · {hms(r.start)}-{hms(r.end)}")
                st.markdown(md(r.snippet))


def tab_transcript(info: VideoInfo) -> None:
    utterances = info.utterances()
    if not utterances:
        st.info("No transcript yet.")
        return
    names = info.names()
    labels = info.speaker_labels()
    c1, c2 = st.columns([3, 2])
    needle = c1.text_input("Filter", key="tfilter", placeholder="Find text in the transcript")
    chosen = c2.multiselect(
        "Speakers", labels, default=labels, format_func=lambda x: spk.display(x, names)
    )
    rows = [
        u
        for u in utterances
        if u["speaker"] in chosen and (not needle or needle.lower() in u["text"].lower())
    ]
    page = st.session_state.get("tpage", 1)
    shown, pages = paginate(rows, page, TRANSCRIPT_PAGE)
    for i, u in enumerate(shown):
        c1, c2 = st.columns([1, 8])
        with c1:
            jump_button(info.video_id, u["start"], key=f"t{page}_{i}")
        color = speaker_color(u["speaker"], labels)
        who = html.escape(spk.display(u["speaker"], names))
        c2.markdown(
            f'<span style="color:{color};font-weight:600">{who}</span>&nbsp; '
            f"{html.escape(u['text'])}",
            unsafe_allow_html=True,
        )
    if pages > 1:
        st.number_input(f"Page (of {pages})", 1, pages, key="tpage")
    st.caption(f"{len(rows)} utterances")


def tab_slides(info: VideoInfo) -> None:
    slides = info.slides()
    if not slides:
        st.info("No slide snapshots (audio-only file, slides turned off, or not processed yet).")
        return
    cols = st.columns(3)
    for i, s in enumerate(slides):
        with cols[i % 3]:
            img = info.paths.frames / s["file"]
            if img.exists():
                st.image(str(img), width="stretch")
            jump_button(
                info.video_id, s["time"], key=f"sl{i}", label=f"▶ Slide {i + 1} · {hms(s['time'])}"
            )
            extra = [hms(t) for t in s.get("appearances", [])[1:]]
            if extra:
                st.caption("Shown again at " + ", ".join(extra))


def tab_alerts(info: VideoInfo) -> None:
    data = info.alerts()
    alerts, dismissed = data["alerts"], data.get("dismissed", [])
    if data.get("llm"):
        st.caption(f"Filtered by {data['llm']}: {len(dismissed)} false positives removed.")
    else:
        st.caption("Keyword matches. Turn on the optional LLM filter to cut false positives.")
    if not alerts:
        st.info("No exam alerts found.")
    names = info.names()
    for i, a in enumerate(alerts):
        with st.container(border=True):
            c1, c2 = st.columns([1, 6])
            with c1:
                jump_button(info.video_id, a["start"], key=f"a{i}")
            with c2:
                phrases = " ".join(f":red-badge[{md(p)}]" for p in a["phrases"])
                who = spk.display(a["speaker"], names) if a.get("speaker") else ""
                st.markdown(f"{phrases} {md(who)}")
                st.markdown(f"*{md(a['context'])}*")
                st.caption(a["reason"])
    if dismissed:
        with st.expander(f"Dismissed by the LLM ({len(dismissed)})"):
            for i, a in enumerate(dismissed):
                jump_button(info.video_id, a["start"], key=f"d{i}")
                st.caption(f"{md(a['context'])} - {a.get('llm', {}).get('reason', '')}")


def tab_speakers(info: VideoInfo) -> None:
    labels = info.speaker_labels()
    if not labels:
        st.info("No transcript yet.")
        return
    if len(labels) == 1:
        st.caption("Diarization was off, so everything is one speaker. Re-process with "
                   "'Speaker labels' on to split speakers.")  # fmt: skip
    names = info.names()
    with st.form("rename"):
        new = {}
        for label in labels:
            color = speaker_color(label, labels)
            st.markdown(f'<span style="color:{color}">●</span> `{label}`', unsafe_allow_html=True)
            new[label] = st.text_input(
                "Name", value=names.get(label, ""), key=f"n_{label}",
                placeholder="e.g. Professor", label_visibility="collapsed",
            )  # fmt: skip
        if st.form_submit_button("Save names"):
            for label, name in new.items():
                spk.rename(info.paths, label, name)
            st.success("Saved. Search results and the transcript use the new names.")


# --- main --------------------------------------------------------------------------------


def main() -> None:
    settings = get_settings()
    if new := st.session_state.pop("select_video", None):
        st.session_state.video_id = new  # safe: no widget has been created yet this run
        st.session_state.update(seek_t=0.0, autoplay=False)
    videos = library(Path(settings.data_dir))
    sidebar(settings, videos)
    process_pending(settings)

    if not videos:
        st.header("Welcome to LectureLens")
        st.markdown(
            "Add a lecture or Zoom recording from the sidebar. LectureLens transcribes it "
            "locally, indexes it for search, grabs slide snapshots, and flags moments "
            "that sound like exam hints."
        )
        return

    prewarm_search(settings.index.embedding_model)
    by_id = {v.video_id: v for v in videos}
    info = by_id[st.session_state.video_id]

    st.subheader(info.name)
    meta = [hms(info.duration) if info.duration else None]
    meta += [f"{len(info.speaker_labels())} speaker(s)", f"{len(info.slides())} slides"]
    meta += [f"{len(info.alerts()['alerts'])} exam alerts"]
    st.caption(" · ".join(m for m in meta if m))

    if info.playable:
        url = media_server().register(info.source)
        st.video(
            url,
            start_time=int(st.session_state.get("seek_t", 0)),
            autoplay=st.session_state.get("autoplay", False),
        )
    else:
        st.warning(f"Original recording not found at `{info.source}`; playback unavailable.")

    tabs = st.tabs(["🔍 Search", "📝 Transcript", "🖼️ Slides", "🚨 Exam alerts", "🗣️ Speakers"])
    with tabs[0]:
        tab_search(settings, info, by_id)
    with tabs[1]:
        tab_transcript(info)
    with tabs[2]:
        tab_slides(info)
    with tabs[3]:
        tab_alerts(info)
    with tabs[4]:
        tab_speakers(info)


main()
