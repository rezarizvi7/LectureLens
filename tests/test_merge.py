from lecturelens.stages.merge import DEFAULT_SPEAKER, assign_speakers, group_utterances, merge


def w(start, end, word="x"):
    return {"start": start, "end": end, "word": word}


TURNS = [
    {"start": 0.0, "end": 5.0, "speaker": "A"},
    {"start": 5.0, "end": 9.0, "speaker": "B"},
    {"start": 12.0, "end": 15.0, "speaker": "A"},
]


def test_word_takes_speaker_with_greatest_overlap():
    # 4.0-5.5 overlaps A by 1.0 and B by 0.5 -> A; 4.8-6.0 overlaps A 0.2, B 1.0 -> B
    out = assign_speakers([w(4.0, 5.5), w(4.8, 6.0)], TURNS)
    assert [x["speaker"] for x in out] == ["A", "B"]


def test_word_in_gap_takes_nearest_turn():
    # Gap 9-12: 9.3-9.6 is nearer B (ends 9.0); 11.5-11.8 is nearer A (starts 12.0).
    out = assign_speakers([w(9.3, 9.6), w(11.5, 11.8)], TURNS)
    assert [x["speaker"] for x in out] == ["B", "A"]


def test_word_after_last_turn_takes_last_turn():
    assert assign_speakers([w(20.0, 20.5)], TURNS)[0]["speaker"] == "A"


def test_no_turns_defaults_to_single_speaker():
    out = assign_speakers([w(0, 1), w(1, 2)], [])
    assert {x["speaker"] for x in out} == {DEFAULT_SPEAKER}


def test_per_word_assignment_splits_a_segment():
    # One Whisper segment spanning a speaker change must be split, not labeled as a whole.
    words = assign_speakers([w(3.0, 3.5, "so"), w(4.0, 4.5, "yes"), w(5.5, 6.0, "why")], TURNS)
    utts = group_utterances(words, [0, 0, 0])
    assert [(u["speaker"], u["text"]) for u in utts] == [("A", "so yes"), ("B", "why")]
    assert utts[1]["start"] == 5.5 and utts[1]["end"] == 6.0


def test_utterances_break_on_segment_boundaries():
    words = assign_speakers([w(0, 1, "a"), w(1, 2, "b")], [])
    assert len(group_utterances(words, [0, 1])) == 2


def test_merge_shapes():
    transcript = {
        "duration": 10.0,
        "segments": [
            {"id": 0, "words": [w(0, 1, "hello"), w(1, 2, "class")]},
            {"id": 1, "words": [w(6, 7, "question")]},
        ],
    }
    merged = merge(transcript, {"turns": TURNS})
    assert merged["diarized"] is True
    assert merged["speakers"] == ["A", "B"]
    assert [u["speaker"] for u in merged["utterances"]] == ["A", "B"]

    plain = merge(transcript, None)
    assert plain["diarized"] is False and plain["speakers"] == [DEFAULT_SPEAKER]
