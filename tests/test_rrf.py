import pytest

from lecturelens.search import fts_query, make_snippet, rrf


def test_rrf_formula():
    scores = rrf([["a", "b"], ["b", "c"]], k=60)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 62)


def test_rrf_rewards_agreement_over_single_top_rank():
    # "b" is 2nd in both lists; "a" is 1st in only one. Agreement should win.
    scores = rrf([["a", "b", "c"], ["d", "b", "e"]], k=60)
    assert next(iter(scores)) == "b"


def test_rrf_is_sorted_and_handles_empty_lists():
    scores = rrf([[], ["x", "y"], []], k=10)
    assert list(scores) == ["x", "y"]
    assert rrf([], k=60) == {}


def test_small_k_sharpens_rank_differences():
    gap_small_k = rrf([["a", "b"]], k=1)
    gap_big_k = rrf([["a", "b"]], k=100)
    assert (gap_small_k["a"] - gap_small_k["b"]) > (gap_big_k["a"] - gap_big_k["b"])


def test_fts_query_strips_syntax():
    assert fts_query('what\'s "on" the exam? (ch. 15)') == "what s on the exam ch 15"
    assert fts_query("?!") == ""


def test_snippet_centers_on_match():
    text = (
        " ".join(["filler"] * 100)
        + " the knapsack problem is on the quiz "
        + " ".join(["more"] * 100)
    )
    snip = make_snippet(text, "knapsack", width=120)
    assert "knapsack" in snip
    assert snip.startswith("...") and snip.endswith("...")
    assert len(snip) <= 130


def test_snippet_ignores_stopwords_and_prefers_dense_matches():
    text = (
        "What we will do today is the intro. "
        + "filler " * 60
        + "the knapsack recurrence is on the exam so learn it. "
        + "tail " * 60
    )
    snip = make_snippet(text, "what will be on the exam knapsack", width=120)
    assert "knapsack" in snip and "exam" in snip
    assert "intro" not in snip


def test_snippet_short_text_unchanged():
    assert make_snippet("short text", "nothing") == "short text"
