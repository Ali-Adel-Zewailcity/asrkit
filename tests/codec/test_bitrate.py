import pytest

from asrkit.codec import (bit_rate_table, bits_per_code, codec_bit_rate, codec_frame_rate, compression_ratio,
                          n_codebooks_for_bit_rate, raw_bit_rate)


def test_raw_and_codec_rates():
    assert raw_bit_rate(24000, 16) == 384_000
    assert raw_bit_rate(16000, 16, channels=2) == 512_000
    assert bits_per_code(1024) == 10
    fr = codec_frame_rate(24000, (2, 4, 5, 8))
    assert fr == 75                                   # 24 000 / 320
    assert codec_bit_rate(fr, 8, 1024) == 6000
    assert compression_ratio(384_000, 6000) == 64


def test_table_of_bandwidths_adds_750_bits_per_stage():
    t = bit_rate_table(75, 1024, [2, 4, 8, 16, 32])
    assert t == {2: 1500, 4: 3000, 8: 6000, 16: 12000, 32: 24000}
    assert codec_bit_rate(75, 1, 1024) == 750


def test_n_codebooks_for_bit_rate():
    assert n_codebooks_for_bit_rate(6000, 75, 1024) == 8
    assert n_codebooks_for_bit_rate(7000, 75, 1024) == 9          # largest count not above the target
    with pytest.raises(ValueError):
        n_codebooks_for_bit_rate(500, 75, 1024)


def test_validation():
    for call in (lambda: raw_bit_rate(0), lambda: bits_per_code(0), lambda: codec_frame_rate(24000, ()),
                 lambda: codec_bit_rate(0, 1, 2), lambda: compression_ratio(1, 0)):
        with pytest.raises(ValueError):
            call()
