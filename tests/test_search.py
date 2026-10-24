"""Index + hybrid search against a real (temporary) LanceDB with fake embeddings."""

import pytest

from lecturelens import speakers
from lecturelens.paths import VideoPaths, read_json
from lecturelens.search import search
from lecturelens.stages.index import IndexSchemaError, index_video, open_table


def _chunks(texts, spk="SPEAKER_00", step=60.0):
    return [
        {"chunk_id": i, "start": i * step, "end": (i + 1) * step, "speakers": [spk], "text": t}
        for i, t in enumerate(texts)
    ]


LECTURE_A = [
    "Welcome to algorithms. Today is about sorting and merge sort.",
    "Dynamic programming stores subproblem answers. Memoization is top down.",
    "Make sure you know the knapsack recurrence, it will be on the exam.",
]
LECTURE_B = [
    "Graph traversal with breadth first search and depth first search.",
    "Dijkstra finds shortest paths with non negative edge weights.",
]


@pytest.fixture
def indexed(settings):
    index_video("aaaa0000aaaa0000", _chunks(LECTURE_A), settings.data_dir, settings.index)
    index_video("bbbb1111bbbb1111", _chunks(LECTURE_B), settings.data_dir, settings.index)
    return settings


def test_search_finds_the_right_chunk_with_timestamp(indexed):
    results = search("knapsack exam", indexed)
    top = results[0]
    assert top.video_id == "aaaa0000aaaa0000"
    assert top.chunk_id == 2
    assert (top.start, top.end) == (120.0, 180.0)
    assert "knapsack" in top.snippet
    assert top.vector_rank is not None and top.fts_rank is not None
    assert top.score > results[-1].score


def test_search_filters_by_video(indexed):
    results = search("search", indexed, video_id="bbbb1111bbbb1111")
    assert results and {r.video_id for r in results} == {"bbbb1111bbbb1111"}


def test_query_prompt_is_used_for_queries_only(indexed, fake_embedder):
    search("shortest paths", indexed)
    doc_calls = [c for c in fake_embedder.calls if c["n"] > 1]
    query_calls = [c for c in fake_embedder.calls if c["n"] == 1]
    prompt = indexed.index.query_prompt
    assert not any(t.startswith(prompt) for c in doc_calls for t in c["texts"])
    assert query_calls[-1]["texts"] == [f"{prompt}shortest paths"]


def test_reindexing_replaces_rows_not_duplicates(indexed):
    index_video("aaaa0000aaaa0000", _chunks(LECTURE_A[:1]), indexed.data_dir, indexed.index)
    table = open_table(indexed.data_dir, indexed.index)
    assert table.count_rows() == 1 + len(LECTURE_B)
    # Vector search always returns neighbours, but the dropped knapsack chunk must be gone.
    assert not [r for r in search("knapsack", indexed) if "knapsack" in r.text]


def test_speaker_display_names_applied(indexed):
    vp = VideoPaths(indexed.data_dir / "aaaa0000aaaa0000").ensure()
    speakers.rename(vp, "SPEAKER_00", "Professor")
    top = search("knapsack", indexed)[0]
    assert top.speakers == ["Professor"] and top.speaker_labels == ["SPEAKER_00"]


def test_punctuation_heavy_query_does_not_crash(indexed):
    assert search('what\'s "on" the exam?? (ch. 15)', indexed)


def test_empty_index_and_empty_query(settings):
    assert search("anything", settings) == []
    assert search("   ", settings) == []


def test_invalid_video_filter_rejected(indexed):
    with pytest.raises(ValueError):
        search("x", indexed, video_id="x' OR '1'='1")


def test_dimension_change_gives_clear_error(indexed, fake_embedder, monkeypatch):
    monkeypatch.setattr(type(fake_embedder), "dim", 32)
    with pytest.raises(IndexSchemaError, match="embedding model changed"):
        index_video("cccc", _chunks(["new text"]), indexed.data_dir, indexed.index)


@pytest.mark.ffmpeg
def test_ingest_end_to_end_is_searchable(sample_video, settings):
    from lecturelens.ingest import ingest

    paths = ingest(sample_video, settings)
    assert read_json(paths.index_marker)["rows"] >= 1
    top = search("recurrence exam", settings)[0]
    assert top.video_id == paths.video_id
    assert "exam" in top.snippet.lower()
