import pytest

from lecturelens.config import ChunkSettings
from lecturelens.stages.chunk import build_chunks, chunk, split_sentences

CFG = ChunkSettings(min_seconds=45, max_seconds=90, overlap_ratio=0.15, sentence_gap_seconds=2.0)


def words_for(text, start, speaker="S0", step=0.5):
    out, t = [], start
    for tok in text.split():
        out.append({"start": t, "end": t + step - 0.05, "word": tok, "speaker": speaker})
        t += step
    return out


def sentences(n, seconds=5.0, speaker_every=None):
    """n back-to-back sentences of `seconds` each; optional speaker alternation."""
    out = []
    for i in range(n):
        spk = f"S{(i // speaker_every) % 2}" if speaker_every else "S0"
        out.append(
            {"start": i * seconds, "end": (i + 1) * seconds, "speaker": spk, "text": f"s{i}."}
        )
    return out


def test_split_on_punctuation_speaker_and_pause():
    words = (
        words_for("Hello class. Today we", 0.0)
        + words_for("learn graphs", 3.0)  # same speaker, short pause -> same sentence
        + words_for("Question?", 4.5, speaker="S1")  # speaker change
        + words_for("Yes indeed", 10.0)  # 5 s pause -> new sentence
    )
    sents = split_sentences(words, CFG)
    assert [s["text"] for s in sents] == [
        "Hello class.",
        "Today we learn graphs",
        "Question?",
        "Yes indeed",
    ]
    assert sents[2]["speaker"] == "S1"


def test_run_on_sentence_is_cut_at_max():
    words = words_for(" ".join(["word"] * 400), 0.0)  # 200 s, no punctuation
    sents = split_sentences(words, CFG)
    assert len(sents) >= 3
    assert all(s["end"] - s["start"] <= CFG.max_seconds for s in sents)


@pytest.mark.parametrize("seconds", [3.0, 5.0, 7.5, 20.0])
def test_chunks_respect_bounds(seconds):
    chunks = build_chunks(sentences(200, seconds), CFG)
    durations = [c["end"] - c["start"] for c in chunks]
    assert all(d <= CFG.max_seconds for d in durations)
    assert all(d >= CFG.min_seconds for d in durations[:-1])


def test_overlap_is_about_15_percent_and_on_sentence_boundaries():
    sents = sentences(200, 5.0)
    chunks = build_chunks(sents, CFG)
    boundaries = {s["start"] for s in sents}
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt["start"] in boundaries
        overlap = prev["end"] - nxt["start"]
        assert 0 < overlap <= 0.15 * (prev["end"] - prev["start"]) + 1e-9
        assert nxt["start"] > prev["start"], "chunks must always make progress"


def test_whole_timeline_is_covered():
    sents = sentences(57, 4.0)
    chunks = build_chunks(sents, CFG)
    assert chunks[0]["start"] == 0.0
    assert chunks[-1]["end"] == sents[-1]["end"]
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt["start"] <= prev["end"], "no gaps between chunks"


def test_short_tail_is_folded_into_previous_chunk():
    # 10 x 5 s = 50 s chunk, then a 5 s leftover -> folded, not a stub chunk.
    chunks = build_chunks(sentences(11, 5.0), CFG.model_copy(update={"overlap_ratio": 0.0}))
    assert len(chunks) == 1
    assert chunks[0]["end"] == 55.0


def test_speakers_are_listed_in_order():
    chunks = build_chunks(sentences(40, 5.0, speaker_every=3), CFG)
    assert chunks[0]["speakers"] == ["S0", "S1"]


def test_empty_and_tiny_inputs():
    assert build_chunks([], CFG) == []
    one = build_chunks(sentences(1, 5.0), CFG)
    assert len(one) == 1 and one[0]["text"] == "s0."


def test_chunk_from_merged():
    merged = {"utterances": [{"words": words_for("One. Two. Three.", 0.0)}]}
    out = chunk(merged, CFG)
    assert out["sentences"] == 3
    assert out["chunks"][0]["text"] == "One. Two. Three."
