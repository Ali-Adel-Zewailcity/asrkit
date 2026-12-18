import pytest

from asrkit.evaluation import (compression_ratio, hallucination_rate, inserted_runs, is_hallucination,
                               longest_repeat_run, macro_average, max_group_disparity, rate_by_group,
                               relative_gap, weighted_average)


def test_runs_and_flags():
    assert inserted_runs("a b c", "a x y b c") == [["x", "y"]]
    assert inserted_runs("a b", "a b") == []
    assert is_hallucination("", "thanks for watching everyone")
    assert not is_hallucination("", "um")
    assert not is_hallucination("the cat sat", "the cat sat down")
    assert is_hallucination("the cat sat", "the cat sat down and then left", min_run=3)
    with pytest.raises(ValueError):
        is_hallucination("a", "b", min_run=0)


def test_rate_and_groups():
    refs = ["", "", "hello", ""]
    hyps = ["you are welcome here", "", "hello", "thank you so much"]
    assert hallucination_rate(refs, hyps) == pytest.approx(0.5)
    flags = [True, False, False, True]
    r = rate_by_group(flags, ["a", "a", "b", "b"])
    assert r == {"a": 0.5, "b": 0.5}
    r2 = rate_by_group(flags, ["a", "b", "b", "b"])
    assert max_group_disparity({"x": 0.1, "y": 0.4}) == pytest.approx(0.3)
    with pytest.raises(ValueError):
        hallucination_rate([], [])
    with pytest.raises(ValueError):
        rate_by_group([True], [])


def test_repetition_measures():
    assert compression_ratio("go " * 50) > 5 > compression_ratio("the quick brown fox jumps over a lazy dog")
    assert compression_ratio("") == 0.0
    assert longest_repeat_run("a b a b a b".split()) == 6
    assert longest_repeat_run("a b c d".split()) == 1
    assert longest_repeat_run([]) == 0


def test_aggregates():
    s = {"clean": 2.5, "noisy": 20.0, "accented": 9.0}
    assert macro_average(s) == pytest.approx(10.5)
    assert weighted_average(s, {"clean": 100, "noisy": 100, "accented": 200}) == pytest.approx((250 + 2000 + 1800) / 400)
    assert relative_gap(2.5, 1.4) == pytest.approx(0.7857, abs=1e-3)
    with pytest.raises(ValueError):
        weighted_average(s, {"clean": 1})
    with pytest.raises(ValueError):
        macro_average({})
