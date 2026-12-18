import math

import pytest

from asrkit.text import (NgramLM, build_task_prefix, deduplicate, find_contaminated, find_near_duplicates, jaccard,
                         language_token, looks_machine_generated, machine_transcript_signals, normalize_for_match,
                         parse_task_sequence, parse_time_token, shingles, time_token, times_to_tokens,
                         tokens_to_segments)


def test_ngram_is_a_distribution_for_every_history():
    lm = NgramLM(6, order=3).fit([[0, 1, 2, 3], [0, 1, 2, 4], [5, 5, 1]])
    for hist in ([], [0], [0, 1], [5, 5], [3, 3]):                # including histories never seen
        total = sum(math.exp(lm.log_prob(hist, t)) for t in range(6)) + math.exp(lm.end_log_prob(hist))
        assert total == pytest.approx(1.0)


def test_ngram_prefers_seen_continuations_and_perplexity():
    lm = NgramLM(5, order=2).fit([[1, 2, 3]] * 10)
    assert lm.log_prob([1], 2) > lm.log_prob([1], 4)
    assert lm.sequence_log_prob([1, 2, 3]) > lm.sequence_log_prob([3, 2, 1])
    assert lm.perplexity([[1, 2, 3]]) < lm.perplexity([[3, 2, 1]])
    assert lm.sequence_log_prob([1], end=False) == pytest.approx(lm.log_prob([], 1))


def test_ngram_validation():
    with pytest.raises(RuntimeError):
        NgramLM(3).log_prob([], 0)
    with pytest.raises(ValueError):
        NgramLM(3).fit([[5]])
    with pytest.raises(ValueError):
        NgramLM(0)
    with pytest.raises(ValueError):
        NgramLM(3, order=2).fit([[0]]).log_prob([], 3)


def test_task_prefix_and_parse():
    assert build_task_prefix("ar") == ["<|startoftranscript|>", "<|ar|>", "<|transcribe|>", "<|notimestamps|>"]
    assert build_task_prefix("ar", "translate", timestamps=True) == ["<|startoftranscript|>", "<|ar|>", "<|translate|>"]
    assert language_token("AR") == "<|ar|>"
    assert "<|ar|>" not in build_task_prefix(None)
    with pytest.raises(ValueError):
        build_task_prefix("ar", "summarise")
    p = parse_task_sequence(build_task_prefix("ar") + ["hello", "world", "<|endoftext|>"])
    assert (p.language, p.task, p.timestamps, p.text_tokens) == ("ar", "transcribe", False, ["hello", "world"])
    p2 = parse_task_sequence(["<|startoftranscript|>", "<|nospeech|>"])
    assert p2.no_speech and p2.language is None


def test_time_tokens_round_trip():
    assert time_token(1.234) == "<|1.24|>"
    assert parse_time_token("<|1.24|>") == pytest.approx(1.24)
    assert parse_time_token("<|ar|>") is None
    segs = [(0.0, 1.5, "hello there"), (1.5, 3.0, "bye")]
    assert tokens_to_segments(times_to_tokens(segs)) == segs
    assert tokens_to_segments(["<|0.00|>", "open", "ended"]) == []
    with pytest.raises(ValueError):
        time_token(-1)
    with pytest.raises(ValueError):
        times_to_tokens([(2.0, 1.0, "x")])


LONG_MACHINE = ("so the next thing we do is we take the output and we feed it back in and then we do it again "
                "and again until it is done")
LONG_HUMAN = "So, the next thing we do: take the output and feed it back in. Then, we do it again, until done."


def test_machine_transcript_detection():
    assert looks_machine_generated(LONG_MACHINE)
    assert looks_machine_generated("THIS IS ALL CAPITAL LETTERS TEXT")
    assert not looks_machine_generated(LONG_HUMAN)
    assert not looks_machine_generated("Short text without commas")           # too short to judge by punctuation
    assert not looks_machine_generated("هذا نص عربي قصير بدون علامات")         # no case in Arabic: never single-case
    assert machine_transcript_signals(LONG_HUMAN)["no_comma"] is False
    assert looks_machine_generated("كلمة " * 30)                               # long and unpunctuated


def test_dedup_and_contamination():
    a = "the quick brown fox jumps over the lazy dog today"
    b = "The quick brown fox jumps over the lazy dog today!"
    c = "something completely different is said right here now"
    assert normalize_for_match(b) == a
    assert jaccard(shingles(a), shingles(b)) == 1.0
    assert find_near_duplicates([a, c, b]) == [(0, 2)]
    assert deduplicate([a, c, b]) == [0, 1]
    assert find_contaminated([c, b, a], [a]) == [1, 2]
    assert find_contaminated([c], []) == []
    assert shingles("") == set()
    with pytest.raises(ValueError):
        find_near_duplicates([a], threshold=0.0)
