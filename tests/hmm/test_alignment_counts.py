from math import comb

from asrkit.hmm import count_alignments


def test_alignment_count_is_binomial_and_huge():
    assert count_alignments(300, 9) == comb(299, 8)
    assert 1.4e15 < count_alignments(300, 9) < 1.5e15     # far too many to list; the trellis shares them
