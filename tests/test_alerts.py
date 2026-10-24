import json
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from lecturelens import llm
from lecturelens.config import AlertSettings
from lecturelens.stages.alerts import compile_phrase, detect, find_phrase_alerts

CFG = AlertSettings(
    phrases=["on the exam", "make sure you know", "important", "quiz"],
    context_seconds=6,
    merge_seconds=10,
)


def words(text, start=0.0, step=0.5, speaker="SPEAKER_00"):
    out, t = [], start
    for tok in text.split():
        out.append({"start": t, "end": t + step - 0.05, "word": tok, "speaker": speaker})
        t += step
    return out


def merged_from(ws):
    return {"utterances": [{"words": ws}]}


# --- phrase pass ------------------------------------------------------------------


def test_phrase_regex_respects_word_boundaries_and_case():
    pat = compile_phrase("on the exam")
    assert pat.search("this is ON THE   exam.")
    assert not pat.search("contest on the examination day")
    assert compile_phrase("quiz").search("quiz?")
    assert not compile_phrase("quiz").search("quizzical")


def test_alert_has_timestamp_reason_and_context():
    ws = words("ok so this will be on the exam. next topic is graphs", start=100.0)
    alerts = find_phrase_alerts(ws, CFG)
    assert len(alerts) == 1
    a = alerts[0]
    assert a["start"] == 102.5  # "on" is the 6th word
    assert a["end"] == pytest.approx(103.95)
    assert a["phrases"] == ["on the exam"]
    assert a["reason"] == 'said "on the exam"'
    assert "will be on the exam." in a["context"]
    assert a["speaker"] == "SPEAKER_00"


def test_nearby_hits_merge_into_one_alert():
    ws = words("make sure you know this proof because it will be on the exam")
    alerts = find_phrase_alerts(ws, CFG)
    assert len(alerts) == 1
    assert alerts[0]["phrases"] == ["make sure you know", "on the exam"]


def test_distant_hits_stay_separate():
    ws = words("quiz on friday") + words("this is important", start=60.0)
    alerts = find_phrase_alerts(ws, CFG)
    assert [a["phrases"] for a in alerts] == [["quiz"], ["important"]]
    assert [a["id"] for a in alerts] == [0, 1]


def test_no_words_or_no_phrases():
    assert find_phrase_alerts([], CFG) == []
    assert find_phrase_alerts(words("on the exam"), AlertSettings(phrases=[])) == []


def test_detect_links_chunks_without_llm():
    ws = words("intro " * 20 + "this is important", start=0.0)
    chunks = [{"chunk_id": 0, "start": 0.0, "end": 5.0}, {"chunk_id": 1, "start": 5.0, "end": 20.0}]
    out = detect(merged_from(ws), chunks, CFG)
    assert out["llm"] is None and out["dismissed"] == []
    assert out["alerts"][0]["chunk_id"] == 1


# --- LLM pass (fake client) ----------------------------------------------------------


class FakeClient:
    def __init__(self, verdict_for=None, stop_reason="end_turn", error=None):
        self.verdict_for = verdict_for or (lambda a: True)
        self.stop_reason = stop_reason
        self.error = error
        self.requests: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if self.error is not None:
            raise self.error
        items = []
        for line in kwargs["messages"][0]["content"].splitlines()[1:-1]:
            a = json.loads(line)
            items.append({"id": a["id"], "exam_relevant": self.verdict_for(a), "reason": "r"})
        text = json.dumps({"items": items})
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            content=[]
            if self.stop_reason == "refusal"
            else [SimpleNamespace(type="text", text=text)],
        )


needs_anthropic = pytest.mark.skipif(
    find_spec("anthropic") is None, reason="llm extra not installed (uv sync --extra llm)"
)

LLM_CFG = CFG.model_copy(update={"llm_provider": "anthropic"})
TWO_HITS = words("this will be on the exam") + words("napoleon was an important figure", start=60.0)


@needs_anthropic
def test_llm_dismisses_false_positives(monkeypatch):
    fake = FakeClient(verdict_for=lambda a: "exam" in a["context"])
    monkeypatch.setattr(llm, "_make_client", lambda key: fake)
    out = detect(merged_from(TWO_HITS), [], LLM_CFG)
    assert [a["phrases"] for a in out["alerts"]] == [["on the exam"]]
    assert [a["phrases"] for a in out["dismissed"]] == [["important"]]
    assert out["alerts"][0]["llm"]["exam_relevant"] is True
    assert out["llm"] == "anthropic:claude-opus-5-5"


@needs_anthropic
def test_llm_request_shape(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(llm, "_make_client", lambda key: fake)
    detect(merged_from(TWO_HITS), [], LLM_CFG)
    req = fake.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert req["fallbacks"] == "default"
    assert llm.FALLBACK_BETA in req["betas"]


@needs_anthropic
def test_llm_batches_requests(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(llm, "_make_client", lambda key: fake)
    many = []
    for i in range(45):
        many += words("quiz", start=i * 30.0)
    out = detect(merged_from(many), [], LLM_CFG)
    assert len(fake.requests) == 3  # 20 + 20 + 5
    assert len(out["alerts"]) == 45


@needs_anthropic
def test_refusal_keeps_alerts(monkeypatch):
    monkeypatch.setattr(llm, "_make_client", lambda key: FakeClient(stop_reason="refusal"))
    out = detect(merged_from(TWO_HITS), [], LLM_CFG)
    assert len(out["alerts"]) == 2 and out["dismissed"] == []


def test_auth_error_keeps_all_alerts(monkeypatch, caplog):
    anthropic = pytest.importorskip("anthropic")
    import httpx2

    resp = httpx2.Response(401, request=httpx2.Request("POST", "https://api.anthropic.com"))
    err = anthropic.AuthenticationError("bad key", response=resp, body=None)
    monkeypatch.setattr(llm, "_make_client", lambda key: FakeClient(error=err))
    out = detect(merged_from(TWO_HITS), [], LLM_CFG)
    assert len(out["alerts"]) == 2 and out["llm"] is None
    assert "ANTHROPIC_API_KEY" in caplog.text


def test_unsupported_provider_skips(caplog):
    cfg = CFG.model_copy(update={"llm_provider": "someother"})
    out = detect(merged_from(TWO_HITS), [], cfg)
    assert len(out["alerts"]) == 2 and out["llm"] is None
    assert "not supported" in caplog.text


# --- ingest integration --------------------------------------------------------------


@pytest.mark.ffmpeg
def test_ingest_writes_alerts_and_reruns_on_phrase_change(sample_video, settings):
    from lecturelens.ingest import ingest
    from lecturelens.paths import read_json

    paths = ingest(sample_video, settings)
    first = read_json(paths.alerts)["alerts"]
    assert any("on the exam" in a["phrases"] for a in first)

    new_alerts = settings.alerts.model_copy(update={"phrases": ["tabulation"]})
    ingest(sample_video, settings.model_copy(update={"alerts": new_alerts}))
    second = read_json(paths.alerts)["alerts"]
    assert [a["phrases"] for a in second] == [["tabulation"]]
