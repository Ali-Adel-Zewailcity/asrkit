import numpy as np
import pytest

from asrkit.codec import (adversarial_generator_loss, combine_losses, discriminator_loss, feature_matching_loss,
                          mel_spectrogram, multiscale_spectral_loss, time_domain_loss)

FS = 24000


def tone(f, n=6000, a=0.3):
    return a * np.sin(2 * np.pi * f * np.arange(n) / FS)


def test_time_domain_loss():
    x = np.array([0.0, 0.5, -0.5])
    assert time_domain_loss(x, x) == 0.0
    assert time_domain_loss(x, x + 0.1) == pytest.approx(0.1)
    assert time_domain_loss([], []) == 0.0
    with pytest.raises(ValueError):
        time_domain_loss([0.0, 1.0], [0.0])


def test_mel_spectrogram_shapes_for_all_seven_windows():
    x = tone(440)
    for e in range(5, 12):
        S = mel_spectrogram(x, FS, 2 ** e)
        assert S.shape[1] == 64 and S.shape[0] >= len(x) // (2 ** e // 4) - 4 and np.all(S >= 0)


def test_spectral_loss_zero_for_identical_and_grows_with_distortion():
    x = tone(440)
    assert multiscale_spectral_loss(x, x, FS) == 0.0
    noise = np.random.default_rng(0).normal(size=len(x))
    losses = [multiscale_spectral_loss(x, x + s * noise, FS) for s in (0.01, 0.05, 0.2)]
    assert losses[0] < losses[1] < losses[2]
    assert multiscale_spectral_loss(x, tone(3000), FS) > multiscale_spectral_loss(x, tone(450), FS)


def test_spectral_loss_is_mean_over_the_scales():
    x, y = tone(440), tone(500) + 0.01
    per = [multiscale_spectral_loss(x, y, FS, window_exponents=[e]) for e in range(5, 12)]
    assert multiscale_spectral_loss(x, y, FS) == pytest.approx(np.mean(per))
    assert len(per) == 7
    with pytest.raises(ValueError):
        multiscale_spectral_loss(x, y, FS, window_exponents=[])


def test_hinge_losses_known_values():
    assert adversarial_generator_loss([np.array([1.5, 2.0])]) == 0.0           # judged real: nothing to fix
    assert adversarial_generator_loss(np.array([0.0, 0.0])) == 1.0
    assert discriminator_loss([np.ones(4)], [-np.ones(4)]) == 0.0               # perfect judge
    assert discriminator_loss([np.zeros(4)], [np.zeros(4)]) == 2.0              # undecided judge
    assert discriminator_loss([np.ones(3), np.zeros(3)], [-np.ones(3), np.zeros(3)]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        discriminator_loss([np.ones(2)], [np.ones(2), np.ones(2)])


def test_generator_and_discriminator_pull_in_opposite_directions():
    d_fake = np.array([-1.0, -1.0])
    assert adversarial_generator_loss(d_fake) > adversarial_generator_loss(d_fake + 1.0)
    assert discriminator_loss(np.ones(2), d_fake) < discriminator_loss(np.ones(2), d_fake + 1.0)


def test_feature_matching_is_relative_and_zero_for_identical():
    rng = np.random.default_rng(1)
    real = [[rng.normal(size=(5, 4)), rng.normal(size=(3, 2))], [rng.normal(size=(7, 1))]]
    assert feature_matching_loss(real, real) == 0.0
    fake = [[a + 0.1 for a in d] for d in real]
    scaled = [[10 * a for a in d] for d in real]
    scaled_fake = [[10 * a + 1.0 for a in d] for d in real]
    assert feature_matching_loss(scaled, scaled_fake) == pytest.approx(feature_matching_loss(real, fake))
    with pytest.raises(ValueError):
        feature_matching_loss(real, real[:1])
    with pytest.raises(ValueError):
        feature_matching_loss([], [])


def test_combine_losses_needs_every_weight():
    assert combine_losses({"t": 2.0, "f": 1.0}, {"t": 0.5, "f": 3.0}) == 4.0
    with pytest.raises(ValueError):
        combine_losses({"t": 1.0, "g": 1.0}, {"t": 1.0})
