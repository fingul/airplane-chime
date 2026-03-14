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
