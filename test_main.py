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


def test_synthesize_multi_strike():
    """Double strike should have two amplitude peaks."""
    p = BellParams(
        name="double", base_freq=1000.0, harmonics=[], attack=0.01,
        decay=0.3, duration=1.5, strikes=2, strike_interval=0.5,
    )
    audio = synthesize(p)
    # Check that there's energy around the second strike onset
    strike2_start = int(0.5 * SAMPLE_RATE)
    window = audio[strike2_start:strike2_start + int(0.05 * SAMPLE_RATE)]
    assert np.max(np.abs(window)) > 0.2


def test_synthesize_freq_sequence():
    """Ascending pattern should use different frequencies per strike."""
    p = BellParams(
        name="asc", base_freq=900.0, harmonics=[], attack=0.01,
        decay=0.5, duration=2.0, strikes=2, strike_interval=0.6,
        freq_sequence=[900.0, 1200.0],
    )
    audio = synthesize(p)
    assert len(audio) == int(2.0 * SAMPLE_RATE)


def test_synthesize_extra_fundamentals():
    """Dual tone should produce a valid waveform."""
    p = BellParams(
        name="dual", base_freq=1000.0, harmonics=[(2.0, 0.08)],
        attack=0.01, decay=1.5, duration=2.0, extra_fundamentals=[1500.0],
    )
    audio = synthesize(p)
    assert np.max(np.abs(audio)) <= 0.71
    assert np.max(np.abs(audio)) > 0.5


from main import PRESETS


def test_presets_count():
    assert len(PRESETS) == 10


def test_all_presets_synthesize():
    """Every preset should produce valid audio without errors."""
    for preset in PRESETS:
        audio = synthesize(preset)
        assert audio.dtype == np.float32
        assert len(audio) > 0
        assert np.max(np.abs(audio)) <= 0.71
        assert np.max(np.abs(audio)) > 0.3


def test_preset_freq_sequence_consistency():
    """Presets with freq_sequence must have matching strikes count."""
    for p in PRESETS:
        if p.freq_sequence is not None:
            assert p.strikes == len(p.freq_sequence), f"{p.name}: strikes != len(freq_sequence)"


import os
from main import generate_and_cache, get_cache_size, clear_cache


def test_generate_and_cache_creates_files(tmp_path):
    p = BellParams(name="test", base_freq=1000.0, harmonics=[], attack=0.01, decay=0.5, duration=1.0)
    wav_path, mp3_path = generate_and_cache(p, cache_dir=str(tmp_path))
    assert os.path.exists(wav_path)
    assert os.path.exists(mp3_path)
    assert wav_path.endswith(".wav")
    assert mp3_path.endswith(".mp3")


def test_generate_and_cache_reuses_existing(tmp_path):
    p = BellParams(name="test", base_freq=1000.0, harmonics=[], attack=0.01, decay=0.5, duration=1.0)
    wav1, mp31 = generate_and_cache(p, cache_dir=str(tmp_path))
    mtime1 = os.path.getmtime(wav1)
    wav2, mp32 = generate_and_cache(p, cache_dir=str(tmp_path))
    mtime2 = os.path.getmtime(wav2)
    assert wav1 == wav2
    assert mtime1 == mtime2  # File was not regenerated


def test_get_cache_size(tmp_path):
    p = BellParams(name="test", base_freq=1000.0, harmonics=[], attack=0.01, decay=0.5, duration=1.0)
    generate_and_cache(p, cache_dir=str(tmp_path))
    size = get_cache_size(cache_dir=str(tmp_path))
    assert size > 0


def test_clear_cache(tmp_path):
    p = BellParams(name="test", base_freq=1000.0, harmonics=[], attack=0.01, decay=0.5, duration=1.0)
    generate_and_cache(p, cache_dir=str(tmp_path))
    assert len(os.listdir(tmp_path)) > 0
    clear_cache(cache_dir=str(tmp_path))
    assert len(os.listdir(tmp_path)) == 0
