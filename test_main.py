# test_main.py
from main import BellParams


def test_bell_params_defaults():
    p = BellParams(name="test", base_freq=1000.0, harmonics=[(2.0, 0.15)], attack=0.01, decay=1.0)
    assert p.sustain_level == 0.0
    assert p.release == 0.5
    assert p.duration == 2.0
    assert p.strikes == 1
    assert p.strike_interval == 0.4
    assert p.freq_sequence is None
    assert p.extra_fundamentals is None


def test_bell_params_with_freq_sequence():
    p = BellParams(
        name="asc", base_freq=900.0, harmonics=[(2.0, 0.15)],
        attack=0.01, decay=1.2, strikes=2, freq_sequence=[900.0, 1200.0],
    )
    assert p.strikes == len(p.freq_sequence)


import numpy as np
from main import synthesize, SAMPLE_RATE


def test_synthesize_returns_float32_array():
    p = BellParams(name="t", base_freq=1000.0, harmonics=[], attack=0.01, decay=0.5, duration=1.0)
    audio = synthesize(p)
    assert audio.dtype == np.float32
    assert len(audio) == SAMPLE_RATE * 1  # 1 second


def test_synthesize_normalized_to_minus_3db():
    p = BellParams(name="t", base_freq=1000.0, harmonics=[(2.0, 0.2)], attack=0.01, decay=1.0, duration=1.5)
    audio = synthesize(p)
    assert np.max(np.abs(audio)) <= 0.71  # -3dB ≈ 0.707, allow small rounding
    assert np.max(np.abs(audio)) > 0.65   # not too quiet


def test_synthesize_has_sharp_attack():
    """Audio should reach significant amplitude within the first 20ms."""
    p = BellParams(name="t", base_freq=1000.0, harmonics=[], attack=0.01, decay=1.0, duration=1.5)
    audio = synthesize(p)
    first_20ms = audio[:int(SAMPLE_RATE * 0.02)]
    assert np.max(np.abs(first_20ms)) > 0.3


def test_synthesize_decays():
    """Last 10% of audio should be much quieter than first 10%."""
    p = BellParams(name="t", base_freq=1000.0, harmonics=[], attack=0.01, decay=0.5, duration=2.0)
    audio = synthesize(p)
    n = len(audio)
    first_chunk = np.max(np.abs(audio[:n // 10]))
    last_chunk = np.max(np.abs(audio[9 * n // 10:]))
    assert last_chunk < first_chunk * 0.1
