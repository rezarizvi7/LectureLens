// LectureLens web UI. Vanilla JS, no build step. Talks to the JSON API in web/api.py.

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const main = $("#main");

const LENS_SVG = `<svg class="lens" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75"
  stroke-linecap="round" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.3 15.3 20 20"/>
  <circle cx="12" cy="9" r="1.9" fill="var(--accent)" stroke="none"/></svg>`;

// ---------- small utilities ----------------------------------------------------------------

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function fmtTime(sec) {
  const t = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(t / 3600);
  const m = Math.floor((t % 3600) / 60);
  const s = String(t % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

function fmtDate(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
}

function plural(n, word, many = `${word}s`) {
  return `${n} ${n === 1 ? word : many}`;
}

function icons() {
  if (window.lucide) window.lucide.createIcons({ attrs: { "stroke-width": 1.75 } });
}

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Escape text, then wrap the given terms in highlighter marks. */
function highlight(text, terms) {
  let html = esc(text);
  const words = (terms || []).filter((t) => t && t.length > 1);
  if (!words.length) return html;
  // Whole words only (plus simple plurals): "exam" marks "exams" but not "example".
  const re = new RegExp(`\\b((?:${words.map((w) => escapeRegExp(esc(w))).join("|")})(?:s|es)?)\\b`, "gi");
  return html.replace(re, '<mark class="hl">$1</mark>');
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: opts.body && !(opts.body instanceof FormData) ? { "Content-Type": "application/json" } : {},
    ...opts,
  });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body.detail) msg = typeof body.detail === "string" ? body.detail : msg;
    } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

function toast(message, kind = "info", { timeout = 4000 } = {}) {
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  const icon = kind === "error" ? "alert-circle" : kind === "success" ? "check" : "info";
  el.innerHTML = `<i data-lucide="${icon}"></i><div class="toast-msg">${esc(message)}</div>`;
  $("#toasts").append(el);
  icons();
  const remove = () => el.remove();
  if (timeout) setTimeout(remove, timeout);
  return {
    el,
    update(msg) {
      $(".toast-msg", el).textContent = msg;
    },
    close: remove,
  };
}

function skeletonCards(n = 6) {
  return Array.from({ length: n }, () => `
    <div class="card lecture-card" aria-hidden="true">
      <div class="thumb skel" style="border-radius:0"></div>
      <div class="card-body">
        <div class="skel skel-line" style="width:70%;height:14px"></div>
        <div class="skel skel-line" style="width:45%"></div>
        <div class="skel skel-line" style="width:55%"></div>
      </div>
    </div>`).join("");
}

function stateBlock({ title, text, action = "", icon = LENS_SVG }) {
  return `<div class="state">${icon}<h2>${esc(title)}</h2><p>${esc(text)}</p>${action}</div>`;
}

// ---------- theme + header ------------------------------------------------------------------

function applyThemeButton() {
  const dark = document.documentElement.dataset.theme !== "light";
  const btn = $("#theme-toggle");
  btn.innerHTML = `<i data-lucide="${dark ? "sun" : "moon"}"></i>`;
  btn.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
  icons();
}

$("#theme-toggle").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
  document.documentElement.dataset.theme = next;
  try {
    localStorage.setItem("ll-theme", next);
  } catch (_) {}
  applyThemeButton();
});

window.addEventListener("scroll", () => $("#header").classList.toggle("scrolled", window.scrollY > 4), { passive: true });

$("#global-search").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("#global-q").value.trim();
  if (q) location.hash = `#/search?q=${encodeURIComponent(q)}`;
});

// ---------- ingest (upload + path) -----------------------------------------------------------

let config = { whisper_models: ["tiny.en", "base.en", "small.en", "medium.en"], defaults: { model: "base.en", diarize: true, slides: true } };

function loadIngestOpts() {
  let saved = {};
  try {
    saved = JSON.parse(localStorage.getItem("ll-ingest") || "{}");
  } catch (_) {}
  return { ...config.defaults, course: "", ...saved };
}

function saveIngestOpts(opts) {
  try {
    localStorage.setItem("ll-ingest", JSON.stringify(opts));
  } catch (_) {}
}

function dropZoneHTML({ compact = false } = {}) {
  const o = loadIngestOpts();
  const models = config.whisper_models.map((m) => `<option ${m === o.model ? "selected" : ""}>${esc(m)}</option>`).join("");
  return `
  <div class="dropzone ${compact ? "compact" : ""}" tabindex="0" role="button"
       aria-label="Drop a lecture video or audio file, or press Enter to browse">
    ${LENS_SVG}
    <h2>Drop a lecture video or audio file</h2>
    <p class="muted" style="margin:6px 0 0">or <button type="button" class="linkish" data-browse>browse</button>
      · MP4, MOV, MKV, WEBM, M4A, MP3, WAV</p>
    <input type="file" hidden accept=".mp4,.mov,.mkv,.webm,.m4a,.mp3,.wav,.avi,video/*,audio/*" data-file />
  </div>
  <details class="ingest-options">
    <summary><i data-lucide="sliders-horizontal"></i> Processing options · large file? add it by path</summary>
    <div class="options-grid">
      <div class="field"><label for="opt-model">Transcription model</label>
        <select class="select" id="opt-model" data-opt="model">${models}</select></div>
      <div class="field"><label for="opt-course">Course tag (optional)</label>
        <input class="input" id="opt-course" data-opt="course" placeholder="e.g. CS 161" value="${esc(o.course || "")}" /></div>
      <div class="field" style="display:flex;flex-direction:column;gap:10px;justify-content:center">
        <label class="switch"><input type="checkbox" data-opt="diarize" ${o.diarize ? "checked" : ""}/> Detect speakers</label>
        <label class="switch"><input type="checkbox" data-opt="slides" ${o.slides ? "checked" : ""}/> Capture slides</label>
        <label class="switch" title="Redo every step even if it was done before (e.g. after changing the model)">
          <input type="checkbox" data-opt="force" data-transient /> Re-run all steps</label>
      </div>
    </div>
    <div class="path-row">
      <label class="input-icon" style="flex:1"><span class="sr-only">File path</span><i data-lucide="file-video"></i>
        <input class="input" data-path placeholder="Or paste a file path, e.g. C:\\Lectures\\week3.mp4" /></label>
      <button class="btn" type="button" data-path-go>Process</button>
    </div>
    <p class="muted" style="font-size:var(--fs-tiny);margin:8px 0 0">Big recordings: adding by path avoids copying the file.</p>
  </details>`;
}

function bindDropZone(root, onStarted) {
  const zone = $(".dropzone", root);
  const input = $("[data-file]", root);
  const readOpts = () => {
    const o = {};
    $$("[data-opt]", root).forEach((el) => (o[el.dataset.opt] = el.type === "checkbox" ? el.checked : el.value.trim()));
    const { force, ...remembered } = o; // "re-run all" is never remembered
    saveIngestOpts(remembered);
    return o;
  };
  $$("[data-opt]", root).forEach((el) => el.addEventListener("change", readOpts));

  const pick = () => input.click();
  zone.addEventListener("click", pick);
  zone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      pick();
    }
  });
  input.addEventListener("change", () => input.files[0] && upload(input.files[0], readOpts(), onStarted));
  ["dragenter", "dragover"].forEach((ev) =>
    zone.addEventListener(ev, (e) => {
      e.preventDefault();
      zone.classList.add("dragover");
    }),
  );
  ["dragleave", "drop"].forEach((ev) => zone.addEventListener(ev, () => zone.classList.remove("dragover")));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    const file = e.dataTransfer.files[0];
    if (file) upload(file, readOpts(), onStarted);
  });

  const pathInput = $("[data-path]", root);
  const goPath = async () => {
    const path = pathInput.value.trim();
    if (!path) return pathInput.focus();
    try {
      await api("/api/ingest/path", { method: "POST", body: JSON.stringify({ path, ...readOpts() }) });
      pathInput.value = "";
      toast("Processing started. It'll appear in your library.", "success");
      onStarted?.();
    } catch (err) {
      toast(err.message, "error", { timeout: 7000 });
    }
  };
  $("[data-path-go]", root).addEventListener("click", goPath);
  pathInput.addEventListener("keydown", (e) => e.key === "Enter" && goPath());
}

function upload(file, opts, onStarted) {
  const form = new FormData();
  form.append("file", file);
  ["model", "course"].forEach((k) => opts[k] && form.append(k, opts[k]));
  form.append("diarize", opts.diarize ? "true" : "false");
  form.append("slides", opts.slides ? "true" : "false");
  const t = toast(`Uploading ${file.name}… 0%`, "info", { timeout: 0 });
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/ingest/upload");
  xhr.upload.onprogress = (e) => e.lengthComputable && t.update(`Uploading ${file.name}… ${Math.round((e.loaded / e.total) * 100)}%`);
  xhr.onload = () => {
    t.close();
    if (xhr.status >= 200 && xhr.status < 300) {
      toast("Upload complete. Processing started.", "success");
      onStarted?.();
    } else {
      let msg = "Upload failed";
      try {
        msg = JSON.parse(xhr.responseText).detail || msg;
      } catch (_) {}
      toast(msg, "error", { timeout: 7000 });
    }
  };
  xhr.onerror = () => {
    t.close();
    toast("Upload failed. Is LectureLens still running?", "error", { timeout: 7000 });
  };
  xhr.send(form);
}

const dialog = $("#upload-dialog");
$("#upload-btn").addEventListener("click", () => {
  $("#upload-dialog-body").innerHTML = dropZoneHTML();
  bindDropZone($("#upload-dialog-body"), () => {
    dialog.close();
    if (!location.hash || location.hash === "#/") route();
    else location.hash = "#/";
  });
  icons();
  dialog.showModal();
});
$("[data-close]", dialog).addEventListener("click", () => dialog.close());
dialog.addEventListener("click", (e) => e.target === dialog && dialog.close());

// ---------- router -----------------------------------------------------------------------------

let cleanups = [];
function onCleanup(fn) {
  cleanups.push(fn);
}

function parseHash() {
  const raw = location.hash.replace(/^#/, "") || "/";
  const [path, query = ""] = raw.split("?");
  return { parts: path.split("/").filter(Boolean), params: new URLSearchParams(query) };
}

function route() {
  cleanups.forEach((fn) => fn());
  cleanups = [];
  const { parts, params } = parseHash();
  window.scrollTo(0, 0);
  if (parts[0] === "lecture" && parts[1]) return viewLecture(parts[1], Number(params.get("t") || 0));
  if (parts[0] === "search") return viewSearch(params.get("q") || "");
  return viewLibrary();
}

window.addEventListener("hashchange", route);

// ---------- library ----------------------------------------------------------------------------

function cardHTML(l) {
  const thumb = l.thumbnail ? `<img src="${esc(l.thumbnail)}" alt="" loading="lazy" />` : LENS_SVG;
  const meta = [
    l.course ? `<span class="pill pill-accent">${esc(l.course)}</span>` : "",
    l.duration ? `<span class="mono">${fmtTime(l.duration)}</span>` : "",
    l.created ? `<span>${esc(fmtDate(l.created))}</span>` : "",
  ].join("");
  if (l.status === "running" || l.status === "queued") {
    return `<div class="card lecture-card" aria-busy="true">
      <div class="thumb">${thumb}</div>
      <div class="card-body">
        <div class="card-title" title="${esc(l.title)}">${esc(l.title)}</div>
        <div class="status-line"><span>${esc(l.label || "Preparing")}…</span><span class="mono">${l.percent ?? 0}%</span></div>
      </div>
      <div class="progress" role="progressbar" aria-label="Processing progress" aria-valuenow="${l.percent ?? 0}"
        aria-valuemin="0" aria-valuemax="100"><span style="width:${Math.max(2, l.percent ?? 0)}%"></span></div>
    </div>`;
  }
  if (l.status === "error") {
    return `<div class="card lecture-card">
      <div class="thumb">${thumb}</div>
      <div class="card-body">
        <div class="card-title" title="${esc(l.title)}">${esc(l.title)}</div>
        <div class="inline-error"><i data-lucide="alert-circle"></i><span>${esc(l.error || "Processing failed")}</span></div>
        ${l.id ? `<button class="btn btn-sm" data-retry="${esc(l.id)}" style="align-self:flex-start"><i data-lucide="refresh-cw"></i>Retry</button>` : ""}
      </div>
    </div>`;
  }
  const c = l.counts || {};
  return `<a class="card lecture-card" href="#/lecture/${esc(l.id)}">
    <div class="thumb">${thumb}</div>
    <div class="card-body">
      <div class="card-title" title="${esc(l.title)}">${esc(l.title)}</div>
      <div class="card-meta">${meta}</div>
      <div class="card-counts">
        <span class="${c.exam ? "exam" : ""}"><i data-lucide="flag"></i>${plural(c.exam || 0, "exam moment")}</span>
        <span><i data-lucide="users"></i>${plural(c.speakers || 0, "speaker")}</span>
      </div>
    </div>
  </a>`;
}

async function viewLibrary() {
  document.title = "LectureLens";
  main.innerHTML = `<div class="page"><div class="grid">${skeletonCards()}</div></div>`;
  let timer = null;
  onCleanup(() => clearTimeout(timer));

  const render = (lectures) => {
    if (!lectures.length) {
      main.innerHTML = `<div class="page">
        <section class="hero"><h1>Bring every lecture into focus.</h1>
          <p>Search what was said, jump to any moment, and see what's likely on the exam.</p></section>
        <div id="dz">${dropZoneHTML()}</div></div>`;
      bindDropZone($("#dz"), refresh);
      icons();
      return;
    }
    const ready = lectures.filter((l) => l.status === "ready").length;
    const existing = $("#lecture-grid");
    const gridHTML = lectures.map(cardHTML).join("");
    if (existing) {
      existing.innerHTML = gridHTML;
      $("#lib-count").textContent = plural(ready, "lecture");
    } else {
      main.innerHTML = `<div class="page">
        <div class="page-head"><div><h1>Library</h1><p class="muted" id="lib-count" style="margin:4px 0 0">${plural(ready, "lecture")}</p></div></div>
        <div id="dz" style="margin-bottom:var(--s-6)">${dropZoneHTML({ compact: true })}</div>
        <div class="grid" id="lecture-grid">${gridHTML}</div></div>`;
      bindDropZone($("#dz"), refresh);
    }
    $$("[data-retry]").forEach((b) =>
      b.addEventListener("click", async () => {
        try {
          await api(`/api/lectures/${b.dataset.retry}/retry`, { method: "POST" });
          toast("Processing restarted", "success");
          refresh();
        } catch (err) {
          toast(err.message, "error", { timeout: 7000 });
        }
      }),
    );
    icons();
  };

  async function refresh() {
    clearTimeout(timer);
    try {
      const { lectures } = await api("/api/lectures");
      render(lectures);
      if (lectures.some((l) => l.status === "running" || l.status === "queued")) timer = setTimeout(refresh, 2000);
    } catch (err) {
      main.innerHTML = `<div class="page">${stateBlock({
        title: "Couldn't load your library",
        text: `${err.message}. Make sure the LectureLens window is still open.`,
        action: '<button class="btn btn-primary" id="retry-lib"><i data-lucide="refresh-cw"></i>Try again</button>',
      })}</div>`;
      $("#retry-lib").addEventListener("click", refresh);
      icons();
    }
  }
  refresh();
}

// ---------- lecture workspace ------------------------------------------------------------------

function speakerPill(spk) {
  return `<span class="pill pill-speaker" style="--c:var(--spk-${spk.color % 6})">${esc(spk.name)}</span>`;
}

function transcriptSkeleton() {
  return Array.from({ length: 8 }, () => `<div class="segment"><div class="skel skel-line" style="width:120px"></div>
    <div class="skel skel-line" style="width:96%"></div><div class="skel skel-line" style="width:80%"></div></div>`).join("");
}

async function viewLecture(id, startAt) {
  main.innerHTML = `<div class="page"><div class="workspace">
    <div class="left-col"><div class="player skel" style="aspect-ratio:16/9"></div></div>
    <div class="transcript-col">${transcriptSkeleton()}</div></div></div>`;

  let data;
  try {
    data = await api(`/api/lectures/${encodeURIComponent(id)}`);
  } catch (err) {
    main.innerHTML = `<div class="page">${stateBlock({
      title: "This lecture isn't available",
      text: err.message,
      action: '<a class="btn btn-primary" href="#/"><i data-lucide="chevron-left"></i>Back to library</a>',
    })}</div>`;
    return icons();
  }
  if (data.status !== "ready") {
    const busy = data.status === "running" || data.status === "queued";
    main.innerHTML = `<div class="page">${stateBlock({
      title: busy ? `${data.label || "Processing"}… ${data.percent ?? 0}%` : "Processing didn't finish",
      text: busy ? "This lecture is still being processed. This page will update when it's ready." : data.error || "",
      action: busy ? "" : `<button class="btn btn-primary" id="retry-one"><i data-lucide="refresh-cw"></i>Retry</button>`,
    })}</div>`;
    if (busy) {
      const t = setTimeout(() => viewLecture(id, startAt), 2500);
      onCleanup(() => clearTimeout(t));
    } else {
      $("#retry-one").addEventListener("click", async () => {
        await api(`/api/lectures/${id}/retry`, { method: "POST" });
        viewLecture(id, startAt);
      });
    }
    return icons();
  }

  document.title = `${data.title} · LectureLens`;
  const spkByLabel = Object.fromEntries(data.speakers.map((s) => [s.label, s]));
  const state = { filter: "", examOnly: false, speaker: "", follow: true, current: -1 };

  main.innerHTML = `<div class="page">
    <div class="lecture-head">
      <a class="back" href="#/"><i data-lucide="chevron-left"></i>Library</a>
    </div>
    <div class="lecture-head">
      <h1>${esc(data.title)}</h1>
      <button class="pill ${data.course ? "pill-accent" : ""}" id="course-btn" aria-label="Edit course tag">
        ${data.course ? esc(data.course) : '<i data-lucide="plus"></i>Course'}</button>
      ${data.duration ? `<span class="mono muted">${fmtTime(data.duration)}</span>` : ""}
    </div>
    <div class="workspace">
      <div class="left-col">
        ${
          data.media_url
            ? `<div class="player"><video id="video" src="${esc(data.media_url)}" controls preload="metadata" playsinline></video></div>`
            : `<div class="player"><div class="player-missing"><div><i data-lucide="file-video"></i>
               <p>The original recording was moved or deleted, so it can't play. The transcript still works.</p></div></div></div>`
        }
        ${
          data.slides.length
            ? `<section aria-label="Slides"><h2 class="section-title">Slides <span class="mono">${data.slides.length}</span></h2>
               <div class="filmstrip" id="filmstrip">${data.slides
                 .map(
                   (s, i) => `<button class="slide-thumb" data-t="${s.time}" data-i="${i}" aria-label="Slide ${i + 1} at ${fmtTime(s.time)}">
                   <img src="${esc(s.url)}" alt="" loading="lazy" /><span class="mono">${fmtTime(s.time)}</span></button>`,
                 )
                 .join("")}</div></section>`
            : ""
        }
        <section class="card panel" aria-label="Speakers">
          <h2 class="section-title">Speakers</h2>
          ${data.speakers
            .map(
              (s) => `<div class="speaker-row"><span class="dot" style="--c:var(--spk-${s.color % 6})"></span>
              <label class="sr-only" for="spk-${s.label}">Name for ${esc(s.label)}</label>
              <input class="input" id="spk-${s.label}" data-label="${s.label}" value="${esc(s.name)}" />
              <span class="mono muted">${fmtTime(s.talk_seconds)}</span></div>`,
            )
            .join("")}
        </section>
        <section class="card panel" aria-label="Exam moments">
          <h2 class="section-title">Exam moments <span class="mono">${data.alerts.length}</span></h2>
          ${
            data.alerts.length
              ? data.alerts
                  .map(
                    (a) => `<div class="moment"><button class="ts mono" data-t="${a.start}">${fmtTime(a.start)}</button>
                    <span>${a.phrases.map((p) => `<span class="pill pill-exam">${esc(p)}</span>`).join(" ")}</span>
                    <p>${esc(a.context)}</p></div>`,
                  )
                  .join("")
              : '<p class="muted" style="margin:0;font-size:var(--fs-small)">No exam hints detected in this lecture.</p>'
          }
          ${
            data.dismissed.length
              ? `<details style="margin-top:8px"><summary class="muted" style="font-size:var(--fs-small);cursor:pointer">
                 ${plural(data.dismissed.length, "false positive")} removed by the AI filter</summary>
                 ${data.dismissed.map((a) => `<div class="moment"><button class="ts mono" data-t="${a.start}">${fmtTime(a.start)}</button><p>${esc(a.context)}</p></div>`).join("")}</details>`
              : ""
          }
        </section>
      </div>

      <div class="transcript-col">
        <div class="toolbar" role="toolbar" aria-label="Transcript tools">
          <label class="input-icon"><span class="sr-only">Find in this lecture</span><i data-lucide="search"></i>
            <input class="input" id="t-filter" type="search" placeholder="Find in this lecture" /></label>
          <button class="chip" id="exam-only" aria-pressed="false"><i data-lucide="flag"></i>Exam moments</button>
          <label class="sr-only" for="spk-filter">Filter by speaker</label>
          <select class="select" id="spk-filter"><option value="">All speakers</option>
            ${data.speakers.map((s) => `<option value="${s.label}">${esc(s.name)}</option>`).join("")}</select>
          <button class="btn btn-sm" id="copy-btn"><i data-lucide="copy"></i>Copy</button>
          <div class="menu">
            <button class="btn btn-sm" id="export-btn" aria-haspopup="true" aria-expanded="false"><i data-lucide="download"></i>Export</button>
            <div class="menu-list" id="export-menu" role="menu" hidden>
              <button role="menuitem" data-fmt="txt"><i data-lucide="file-text"></i>Plain text (.txt)</button>
              <button role="menuitem" data-fmt="md"><i data-lucide="file-text"></i>Markdown (.md)</button>
              <button role="menuitem" data-fmt="srt"><i data-lucide="captions"></i>Subtitles (.srt)</button>
            </div>
          </div>
        </div>
        <div class="segments" id="segments" aria-live="off"></div>
      </div>
    </div>
    <button class="btn btn-primary resume" id="resume" hidden><i data-lucide="locate-fixed"></i>Resume auto-scroll</button>
  </div>`;

  const video = $("#video");
  const segBox = $("#segments");
  const segs = data.segments;
  const starts = segs.map((s) => s.start);

  function seek(t, play = true) {
    if (!video) return;
    video.currentTime = Math.max(0, t);
    state.follow = true;
    $("#resume").hidden = true;
    if (play) video.play().catch(() => {});
  }

  function visible(seg) {
    if (state.examOnly && !seg.exam) return false;
    if (state.speaker && seg.speaker !== state.speaker) return false;
    if (state.filter && !seg.text.toLowerCase().includes(state.filter.toLowerCase())) return false;
    return true;
  }

  function renderSegments() {
    const shown = segs.filter(visible);
    if (!shown.length) {
      segBox.innerHTML = stateBlock({
        title: "Nothing in focus here",
        text: state.filter ? `No lines match "${state.filter}" with the current filters.` : "No lines match the current filters.",
        action: '<button class="btn" id="clear-filters">Clear filters</button>',
      });
      $("#clear-filters").addEventListener("click", () => {
        state.filter = "";
        state.examOnly = false;
        state.speaker = "";
        $("#t-filter").value = "";
        $("#spk-filter").value = "";
        $("#exam-only").setAttribute("aria-pressed", "false");
        renderSegments();
      });
      return icons();
    }
    const terms = state.filter ? [state.filter] : [];
    segBox.innerHTML = shown
      .map((s) => {
        const spk = spkByLabel[s.speaker] || { name: s.speaker, color: 0 };
        return `<article class="segment ${s.id === state.current ? "current" : ""}" id="seg-${s.id}" data-i="${s.id}">
          <div class="segment-meta">${speakerPill(spk)}
            <button class="ts mono" data-t="${s.start}" aria-label="Play from ${fmtTime(s.start)}">${fmtTime(s.start)}</button>
            ${s.exam ? `<span class="pill pill-exam" title="${esc(s.exam_reason || "")}"><i data-lucide="flag"></i>Likely on exam</span>` : ""}
          </div>
          <p class="segment-text">${highlight(s.text, terms)}</p></article>`;
      })
      .join("");
    icons();
  }

  function currentIndex(t) {
    let lo = 0;
    let hi = starts.length - 1;
    let ans = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (starts[mid] <= t + 0.05) {
        ans = mid;
        lo = mid + 1;
      } else hi = mid - 1;
    }
    return ans;
  }

  let programmatic = false;
  function markCurrent() {
    const i = currentIndex(video.currentTime);
    if (i === state.current) return;
    $(`#seg-${state.current}`)?.classList.remove("current");
    state.current = i;
    const el = $(`#seg-${i}`);
    el?.classList.add("current");
    if (el && state.follow && !video.paused) {
      programmatic = true;
      el.scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
      setTimeout(() => (programmatic = false), 600);
    }
    // Active slide in the filmstrip.
    let active = -1;
    data.slides.forEach((s, k) => s.time <= video.currentTime + 0.5 && (active = k));
    $$(".slide-thumb").forEach((b) => b.classList.toggle("active", Number(b.dataset.i) === active));
  }

  // Manual scrolling while playing pauses auto-follow until the user asks for it again.
  const stopFollow = () => {
    if (programmatic || !video || video.paused || !state.follow) return;
    state.follow = false;
    $("#resume").hidden = false;
  };
  window.addEventListener("wheel", stopFollow, { passive: true });
  window.addEventListener("touchmove", stopFollow, { passive: true });
  onCleanup(() => {
    window.removeEventListener("wheel", stopFollow);
    window.removeEventListener("touchmove", stopFollow);
  });
  $("#resume").addEventListener("click", () => {
    state.follow = true;
    $("#resume").hidden = true;
    state.current = -1;
    markCurrent();
  });

  if (video) {
    video.addEventListener("timeupdate", markCurrent);
    video.addEventListener("seeked", markCurrent);
    video.addEventListener(
      "loadedmetadata",
      () => {
        if (startAt > 0) seek(startAt, true);
      },
      { once: true },
    );
    video.addEventListener("error", () => toast("This video format can't play in the browser, but the transcript still works.", "error", { timeout: 8000 }));
    onCleanup(() => video.pause());
  }

  // Clicks on any timestamp / slide / moment seek the player.
  const onSeekClick = (e) => {
    const btn = e.target.closest("[data-t]");
    if (btn && main.contains(btn)) seek(Number(btn.dataset.t));
  };
  main.addEventListener("click", onSeekClick);
  onCleanup(() => main.removeEventListener("click", onSeekClick));

  $("#t-filter").addEventListener("input", (e) => {
    state.filter = e.target.value.trim();
    renderSegments();
  });
  $("#exam-only").addEventListener("click", (e) => {
    state.examOnly = !state.examOnly;
    e.currentTarget.setAttribute("aria-pressed", String(state.examOnly));
    renderSegments();
  });
  $("#spk-filter").addEventListener("change", (e) => {
    state.speaker = e.target.value;
    renderSegments();
  });

  $("#copy-btn").addEventListener("click", async () => {
    const text = segs
      .filter(visible)
      .map((s) => `[${fmtTime(s.start)}] ${(spkByLabel[s.speaker] || { name: s.speaker }).name}: ${s.text}`)
      .join("\n");
    try {
      await navigator.clipboard.writeText(text);
      toast("Transcript copied", "success");
    } catch (_) {
      toast("Couldn't access the clipboard", "error");
    }
  });

  const menu = $("#export-menu");
  const exportBtn = $("#export-btn");
  const closeMenu = () => {
    menu.hidden = true;
    exportBtn.setAttribute("aria-expanded", "false");
  };
  exportBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    menu.hidden = !menu.hidden;
    exportBtn.setAttribute("aria-expanded", String(!menu.hidden));
    if (!menu.hidden) $("button", menu).focus();
  });
  $$("[data-fmt]", menu).forEach((b) =>
    b.addEventListener("click", () => {
      closeMenu();
      const a = document.createElement("a");
      a.href = `/api/lectures/${id}/export?format=${b.dataset.fmt}`;
      a.download = "";
      a.click();
    }),
  );
  document.addEventListener("click", closeMenu);
  onCleanup(() => document.removeEventListener("click", closeMenu));

  // Speaker renames save on Enter or when the field loses focus.
  $$("[data-label]").forEach((input) => {
    const save = async () => {
      const label = input.dataset.label;
      if (input.value.trim() === spkByLabel[label].name) return;
      try {
        const { speakers } = await api(`/api/lectures/${id}/speakers/${label}`, {
          method: "PUT",
          body: JSON.stringify({ name: input.value }),
        });
        speakers.forEach((s) => (spkByLabel[s.label] = s));
        input.value = spkByLabel[label].name;
        const opt = $(`#spk-filter option[value="${label}"]`);
        if (opt) opt.textContent = spkByLabel[label].name;
        renderSegments();
        toast(`Saved as "${spkByLabel[label].name}"`, "success");
      } catch (err) {
        toast(err.message, "error");
      }
    };
    input.addEventListener("change", save);
    input.addEventListener("keydown", (e) => e.key === "Enter" && input.blur());
  });

  // Course tag: click the pill to edit it inline.
  $("#course-btn").addEventListener("click", function editCourse() {
    const btn = $("#course-btn");
    const input = document.createElement("input");
    input.className = "input";
    input.style.cssText = "width:160px;height:28px;font-size:var(--fs-small)";
    input.value = data.course || "";
    input.placeholder = "Course, e.g. CS 161";
    input.setAttribute("aria-label", "Course tag");
    btn.replaceWith(input);
    input.focus();
    const done = async (save) => {
      if (save) {
        try {
          const meta = await api(`/api/lectures/${id}`, { method: "PATCH", body: JSON.stringify({ course: input.value }) });
          data.course = meta.course || null;
        } catch (err) {
          toast(err.message, "error");
        }
      }
      const nb = document.createElement("button");
      nb.id = "course-btn";
      nb.className = `pill ${data.course ? "pill-accent" : ""}`;
      nb.setAttribute("aria-label", "Edit course tag");
      nb.innerHTML = data.course ? esc(data.course) : '<i data-lucide="plus"></i>Course';
      input.replaceWith(nb);
      nb.addEventListener("click", editCourse);
      icons();
    };
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") done(true);
      if (e.key === "Escape") done(false);
    });
    input.addEventListener("blur", () => input.isConnected && done(true));
  });

  renderSegments();
  icons();
  if (!video && startAt > 0) $(`#seg-${currentIndex(startAt)}`)?.scrollIntoView({ block: "center" });
}

// ---------- search -------------------------------------------------------------------------------

const RELEVANCE = { strong: [3, "Strong match"], good: [2, "Good match"], related: [1, "Related"] };

function relevanceHTML(level) {
  const [bars, label] = RELEVANCE[level] || RELEVANCE.related;
  return `<div class="relevance" aria-label="${label}"><div class="bars">${[1, 2, 3]
    .map((i) => `<i class="${i <= bars ? "on" : ""}"></i>`)
    .join("")}</div><span>${label}</span></div>`;
}

async function viewSearch(q) {
  document.title = q ? `${q} · LectureLens` : "Search · LectureLens";
  $("#global-q").value = "";
  main.innerHTML = `<div class="page">
    <form class="search-hero" id="search-form" role="search">
      <label class="input-icon"><span class="sr-only">Search across all your lectures</span>${LENS_SVG.replace('class="lens"', 'class="lucide"')}
        <input class="input" id="search-q" type="search" value="${esc(q)}" autocomplete="off"
          placeholder="Search across all your lectures… e.g. 'when did we cover eigenvalues?'" /></label>
    </form>
    <div id="results"></div></div>`;
  const input = $("#search-q");
  $("#search-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const v = input.value.trim();
    if (v) location.hash = `#/search?q=${encodeURIComponent(v)}`;
  });
  if (!q) {
    $("#results").innerHTML = stateBlock({
      title: "What do you want to find?",
      text: "Ask in your own words. LectureLens matches meaning as well as exact terms, across every lecture.",
    });
    input.focus();
    return;
  }
  const box = $("#results");
  box.innerHTML = Array.from({ length: 4 }, () => `<div class="card result" style="margin-top:12px" aria-hidden="true">
    <div><div class="skel skel-line" style="width:60px"></div></div>
    <div><div class="skel skel-line" style="width:95%"></div><div class="skel skel-line" style="width:70%"></div></div><div></div></div>`).join("");

  try {
    const res = await api(`/api/search?q=${encodeURIComponent(q)}`);
    if (!res.groups.length) {
      box.innerHTML = stateBlock({
        title: "Nothing in focus for that search",
        text: "Try fewer or different words, describe the idea instead of an exact phrase, or check that the lecture has finished processing.",
        action: '<a class="btn" href="#/"><i data-lucide="library"></i>Browse your library</a>',
      });
      return icons();
    }
    box.innerHTML = res.groups
      .map(
        (g) => `<section class="result-group"><h2><i data-lucide="file-video"></i><a href="#/lecture/${esc(g.lecture.id)}" style="color:inherit">${esc(g.lecture.title)}</a>
          <span class="mono muted" style="font-weight:400">${plural(g.results.length, "match", "matches")}</span></h2>
          ${g.results
            .map(
              (r) => `<a class="card result" href="#/lecture/${esc(g.lecture.id)}?t=${Math.floor(r.start)}">
                <div class="when"><span class="mono">${fmtTime(r.start)}</span><span class="muted" style="font-size:var(--fs-small)">${esc(r.speakers.join(", "))}</span></div>
                <p>${highlight(r.snippet, res.terms)}</p>${relevanceHTML(r.relevance)}</a>`,
            )
            .join("")}</section>`,
      )
      .join("");
    // Signature moment: the highlighter sweeps across matches as results land.
    requestAnimationFrame(() => box.classList.add("sweep"));
    icons();
  } catch (err) {
    box.innerHTML = stateBlock({
      title: "Search didn't work",
      text: err.message,
      action: '<button class="btn btn-primary" id="retry-search"><i data-lucide="refresh-cw"></i>Try again</button>',
    });
    $("#retry-search").addEventListener("click", () => viewSearch(q));
    icons();
  }
}

// ---------- keyboard shortcuts -------------------------------------------------------------------

function typingIn(el) {
  return el && (el.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName));
}

document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "/" && !typingIn(document.activeElement)) {
    e.preventDefault();
    ($("#t-filter") || $("#search-q") || $("#global-q")).focus();
    return;
  }
  const video = $("#video");
  if (!video || typingIn(document.activeElement) || dialog.open) return;
  if (e.key === " " && document.activeElement?.tagName !== "BUTTON") {
    e.preventDefault();
    video.paused ? video.play().catch(() => {}) : video.pause();
  } else if (e.key === "j" || e.key === "J") {
    video.currentTime = Math.max(0, video.currentTime - 10);
  } else if (e.key === "l" || e.key === "L") {
    video.currentTime = Math.min(video.duration || Infinity, video.currentTime + 10);
  }
});

// ---------- boot ---------------------------------------------------------------------------------

applyThemeButton();
api("/api/config")
  .then((c) => (config = c))
  .catch(() => {})
  .finally(route);
