from __future__ import annotations
from dataclasses import dataclass, field

from loguru import logger


SAMPLE_RATE = 44100


@dataclass
class BellParams:
    name: str
    base_freq: float
    harmonics: list[tuple[float, float]]
    attack: float
    decay: float
    sustain_level: float = 0.0
    release: float = 0.5
    duration: float = 2.0
    strikes: int = 1
    strike_interval: float = 0.4
    freq_sequence: list[float] | None = None
    extra_fundamentals: list[float] | None = None


def main():
    print("Hello from airplane-bell!")


if __name__ == "__main__":
    main()
