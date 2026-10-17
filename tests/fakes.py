"""Fake model objects so tests never download weights."""

from __future__ import annotations

from types import SimpleNamespace

WORD_SECONDS = 0.4

# (start_seconds, text) — fits inside the 24 s fixture clip. Line 3 repeats line 2 on purpose
# (a typical Whisper hallucination loop) and must be dropped.
FAKE_LECTURE = [
    (0.5, "Welcome back everyone."),
    (3.0, "Today we cover dynamic programming and memoization."),
    (6.5, "Today we cover dynamic programming and memoization."),
    (10.0, "Make sure you know the recurrence, it will be on the exam."),
    (15.5, "Next we look at tabulation with a small example."),
    (20.0, "Any questions so far?"),
]


def fake_segments(script=FAKE_LECTURE) -> list[SimpleNamespace]:
    segs = []
    for i, (start, text) in enumerate(script):
        words = []
        t = start
        for token in text.split():
            words.append(
                SimpleNamespace(
                    start=t, end=t + WORD_SECONDS - 0.05, word=" " + token, probability=0.9
                )
            )
            t += WORD_SECONDS
        segs.append(
            SimpleNamespace(
                id=i,
                seek=0,
                start=start,
                end=words[-1].end,
                text=" " + text,
                words=words,
                avg_logprob=-0.2,
                no_speech_prob=0.01,
            )
        )
    return segs


class FakeWhisperModel:
    def __init__(self, *args, fail_with: Exception | None = None, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.fail_with = fail_with
        self.calls: list[dict] = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        if self.fail_with is not None:
            raise self.fail_with
        return iter(fake_segments()), SimpleNamespace(language="en")


class FakeAnnotation:
    def __init__(self, turns: list[tuple[float, float, str]]):
        self.turns = turns

    def itertracks(self, yield_label: bool = False):
        for i, (start, end, label) in enumerate(self.turns):
            yield SimpleNamespace(start=start, end=end), i, label


# Speaker turns matching FAKE_LECTURE: a student asks the last question.
FAKE_TURNS = [(0.0, 19.8, "SPEAKER_00"), (20.0, 24.0, "SPEAKER_01")]


class FakeDiarizationPipeline:
    def __init__(self, turns=FAKE_TURNS):
        self.turns = turns
        self.calls: list[dict] = []

    def __call__(self, file, **kwargs):
        self.calls.append({"file": file, **kwargs})
        return SimpleNamespace(
            speaker_diarization=FakeAnnotation(self.turns),
            exclusive_speaker_diarization=FakeAnnotation(self.turns),
        )
