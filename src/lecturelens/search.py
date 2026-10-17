"""Hybrid search: vector + full-text candidates fused with reciprocal rank fusion."""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from lecturelens import embed, speakers
from lecturelens.config import Settings
from lecturelens.paths import VideoPaths
from lecturelens.stages.index import open_table

log = logging.getLogger(__name__)

SNIPPET_CHARS = 280
VIDEO_ID_RE = re.compile(r"^[0-9a-f]+$")
# Words too common to anchor a snippet on.
_STOPWORDS_TEXT = (
    "the and for are but not you all any can her was one our out his has had how its may "
    "new now old see two way who did get let put say she too use what when where which "
    "will with would this that there their them they then than from have been were into "
    "about does just like some such only also very more most other over your"
)
STOPWORDS = frozenset(_STOPWORDS_TEXT.split())


@dataclass
class SearchResult:
    video_id: str
    chunk_id: int
    start: float
    end: float
    speakers: list[str]
    snippet: str
    text: str
    score: float
    vector_rank: int | None = None
    fts_rank: int | None = None
    speaker_labels: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank), rank from 1."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return dict(sorted(scores.items(), key=lambda kv: kv[1], reverse=True))


def fts_query(text: str) -> str:
    """Strip characters the FTS query parser treats as syntax."""
    return " ".join(re.findall(r"\w+", text))


def _best_anchor(lower: str, terms: list[str], width: int) -> int | None:
    """Offset of the term occurrence whose window holds the most distinct query terms."""
    hits = [(m.start(), t) for t in terms for m in re.finditer(rf"\b{re.escape(t)}", lower)]
    if not hits:
        return None
    best_pos, best_score = None, -1
    for pos, _ in sorted(hits):
        lo, hi = pos - width // 3, pos - width // 3 + width
        score = len({t for p, t in hits if lo <= p < hi})
        if score > best_score:
            best_pos, best_score = pos, score
    return best_pos


def make_snippet(text: str, query: str, width: int = SNIPPET_CHARS) -> str:
    if len(text) <= width:
        return text
    terms = [
        t for t in dict.fromkeys(re.findall(r"\w+", query.lower()))
        if len(t) > 2 and t not in STOPWORDS
    ]  # fmt: skip
    center = _best_anchor(text.lower(), terms, width)
    if center is None:
        return text[:width].rsplit(" ", 1)[0] + " ..."
    start = max(0, center - width // 3)
    end = min(len(text), start + width)
    start = max(0, end - width)
    snippet = text[start:end]
    if start > 0:
        snippet = "... " + snippet.split(" ", 1)[-1]
    if end < len(text):
        snippet = snippet.rsplit(" ", 1)[0] + " ..."
    return snippet


def _where(video_id: str | None) -> str | None:
    if video_id is None:
        return None
    if not VIDEO_ID_RE.match(video_id):
        raise ValueError(f"invalid video id {video_id!r}")
    return f"video_id = '{video_id}'"


def search(
    query: str,
    settings: Settings,
    *,
    video_id: str | None = None,
    top_k: int | None = None,
) -> list[SearchResult]:
    query = query.strip()
    if not query:
        return []
    cfg = settings.index
    table = open_table(settings.data_dir, cfg)
    if table is None or table.count_rows() == 0:
        log.warning("index is empty; ingest a recording first")
        return []
    top_k = top_k or cfg.top_k
    where = _where(video_id)

    rows: dict[str, dict] = {}

    vec = embed.embed_query(query, cfg)
    vq = table.search(vec, query_type="vector").limit(cfg.candidates)
    if where:
        vq = vq.where(where, prefilter=True)
    vector_hits = vq.to_list()
    for r in vector_hits:
        rows[r["id"]] = r

    fts_hits: list[dict] = []
    q = fts_query(query)
    if q:
        try:
            fq = table.search(q, query_type="fts").limit(cfg.candidates)
            if where:
                fq = fq.where(where, prefilter=True)
            fts_hits = fq.to_list()
        except Exception as e:  # noqa: BLE001 - keyword search is best-effort
            log.warning("full-text search failed (%s); using vector results only", e)
    for r in fts_hits:
        rows.setdefault(r["id"], r)

    vector_ids = [r["id"] for r in vector_hits]
    fts_ids = [r["id"] for r in fts_hits]
    fused = rrf([vector_ids, fts_ids], k=cfg.rrf_k)

    names_cache: dict[str, dict[str, str]] = {}
    results: list[SearchResult] = []
    for doc_id, score in list(fused.items())[:top_k]:
        r = rows[doc_id]
        vid = r["video_id"]
        if vid not in names_cache:
            names_cache[vid] = speakers.load_names(VideoPaths(Path(settings.data_dir) / vid))
        labels = list(r["speakers"])
        results.append(
            SearchResult(
                video_id=vid,
                chunk_id=int(r["chunk_id"]),
                start=float(r["start"]),
                end=float(r["end"]),
                speakers=speakers.display_many(labels, names_cache[vid]),
                speaker_labels=labels,
                snippet=make_snippet(r["text"], query),
                text=r["text"],
                score=round(score, 5),
                vector_rank=vector_ids.index(doc_id) + 1 if doc_id in vector_ids else None,
                fts_rank=fts_ids.index(doc_id) + 1 if doc_id in fts_ids else None,
            )
        )
    return results
