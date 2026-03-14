from __future__ import annotations
import hashlib
import json
import os
from dataclasses import asdict, dataclass, field

from loguru import logger
import scipy.io.wavfile as wavfile
from pydub import AudioSegment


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


import numpy as np


def _make_adsr_envelope(n_samples: int, attack: float, decay: float, sustain_level: float, release: float) -> np.ndarray:
    """Create an ADSR envelope array. Attack is linear, decay/release are exponential."""
    sr = SAMPLE_RATE
    attack_samples = int(attack * sr)
    decay_samples = int(decay * sr)
    release_samples = int(release * sr)
    sustain_samples = max(0, n_samples - attack_samples - decay_samples - release_samples)

    # Attack: linear ramp 0->1
    env_attack = np.linspace(0, 1, attack_samples, dtype=np.float32) if attack_samples > 0 else np.array([], dtype=np.float32)

    # Decay: exponential 1->sustain_level
    if decay_samples > 0:
        decay_curve = np.exp(-np.linspace(0, 5, decay_samples))
        env_decay = (sustain_level + (1.0 - sustain_level) * decay_curve).astype(np.float32)
    else:
        env_decay = np.array([], dtype=np.float32)

    # Sustain: constant
    env_sustain = np.full(sustain_samples, sustain_level, dtype=np.float32)

    # Release: exponential sustain_level->0
    if release_samples > 0:
        release_curve = np.exp(-np.linspace(0, 5, release_samples))
        env_release = (sustain_level * release_curve).astype(np.float32)
    else:
        env_release = np.array([], dtype=np.float32)

    envelope = np.concatenate([env_attack, env_decay, env_sustain, env_release])
    # Pad or trim to exact length
    if len(envelope) < n_samples:
        envelope = np.pad(envelope, (0, n_samples - len(envelope)))
    else:
        envelope = envelope[:n_samples]
    return envelope


def _synthesize_tone(freq: float, harmonics: list[tuple[float, float]], n_samples: int) -> np.ndarray:
    """Generate a sine tone with harmonic overtones."""
    t = np.arange(n_samples, dtype=np.float32) / SAMPLE_RATE
    signal = np.sin(2 * np.pi * freq * t)
    for ratio, amp in harmonics:
        signal += amp * np.sin(2 * np.pi * freq * ratio * t)
    return signal.astype(np.float32)


def synthesize(params: BellParams) -> np.ndarray:
    """Synthesize a bell sound from parameters. Returns float32 array at SAMPLE_RATE."""
    total_samples = int(params.duration * SAMPLE_RATE)
    output = np.zeros(total_samples, dtype=np.float32)

    for strike_idx in range(params.strikes):
        onset_sample = int(strike_idx * params.strike_interval * SAMPLE_RATE)
        remaining = total_samples - onset_sample
        if remaining <= 0:
            break

        # Determine frequency for this strike
        if params.freq_sequence is not None and strike_idx < len(params.freq_sequence):
            freq = params.freq_sequence[strike_idx]
        else:
            freq = params.base_freq

        # Synthesize tone
        tone = _synthesize_tone(freq, params.harmonics, remaining)

        # Add extra fundamentals if present
        if params.extra_fundamentals:
            for extra_freq in params.extra_fundamentals:
                tone += _synthesize_tone(extra_freq, params.harmonics, remaining)

        # Apply ADSR envelope
        envelope = _make_adsr_envelope(remaining, params.attack, params.decay, params.sustain_level, params.release)
        tone *= envelope

        # Mix into output
        output[onset_sample:onset_sample + remaining] += tone[:remaining]

    # Normalize to -3dB headroom
    peak = np.max(np.abs(output))
    if peak > 0:
        output = output * (0.707 / peak)

    logger.debug(f"Synthesized '{params.name}': {params.duration}s, {total_samples} samples")
    return output.astype(np.float32)


def _calc_duration(strikes: int, strike_interval: float, decay: float, release: float) -> float:
    return max(2.0, (strikes - 1) * strike_interval + decay + release + 0.2)


PRESETS: list[BellParams] = [
    BellParams(name="Single Ding", base_freq=1200, harmonics=[(2.0, 0.15), (3.0, 0.08)],
               attack=0.01, decay=1.5, duration=_calc_duration(1, 0.4, 1.5, 0.5)),
    BellParams(name="Double Ding", base_freq=1200, harmonics=[(2.0, 0.15), (3.0, 0.08)],
               attack=0.01, decay=1.2, strikes=2, strike_interval=0.4,
               duration=_calc_duration(2, 0.4, 1.2, 0.5)),
    BellParams(name="Low Chime", base_freq=700, harmonics=[(2.0, 0.20), (3.0, 0.12)],
               attack=0.01, decay=2.0, duration=_calc_duration(1, 0.4, 2.0, 0.5)),
    BellParams(name="High Chime", base_freq=2000, harmonics=[(2.0, 0.10)],
               attack=0.01, decay=1.0, duration=_calc_duration(1, 0.4, 1.0, 0.5)),
    BellParams(name="Ascending", base_freq=900, harmonics=[(2.0, 0.15), (3.0, 0.08)],
               attack=0.01, decay=1.2, strikes=2, strike_interval=0.5,
               freq_sequence=[900.0, 1200.0], duration=_calc_duration(2, 0.5, 1.2, 0.5)),
    BellParams(name="Descending", base_freq=1200, harmonics=[(2.0, 0.15), (3.0, 0.08)],
               attack=0.01, decay=1.2, strikes=2, strike_interval=0.5,
               freq_sequence=[1200.0, 900.0], duration=_calc_duration(2, 0.5, 1.2, 0.5)),
    BellParams(name="Triple Chime", base_freq=1000, harmonics=[(2.0, 0.12), (3.0, 0.06)],
               attack=0.01, decay=1.0, strikes=3, strike_interval=0.4,
               duration=_calc_duration(3, 0.4, 1.0, 0.5)),
    BellParams(name="Soft Gong", base_freq=600, harmonics=[(2.0, 0.25), (3.0, 0.15), (4.0, 0.10)],
               attack=0.01, decay=3.0, duration=_calc_duration(1, 0.4, 3.0, 0.5)),
    BellParams(name="Dual Tone", base_freq=1000, harmonics=[(2.0, 0.08)],
               attack=0.01, decay=1.5, extra_fundamentals=[1500.0],
               duration=_calc_duration(1, 0.4, 1.5, 0.5)),
    BellParams(name="Crystal Bell", base_freq=2500, harmonics=[(2.0, 0.05)],
               attack=0.01, decay=1.8, duration=_calc_duration(1, 0.4, 1.8, 0.5)),
]


CACHE_DIR = "cache"


def _params_hash(params: BellParams) -> str:
    data = asdict(params)
    return hashlib.md5(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


def generate_and_cache(params: BellParams, cache_dir: str = CACHE_DIR) -> tuple[str, str]:
    """Synthesize and cache as WAV + MP3. Returns (wav_path, mp3_path)."""
    os.makedirs(cache_dir, exist_ok=True)
    h = _params_hash(params)
    safe_name = params.name.replace(" ", "_").lower()
    wav_path = os.path.join(cache_dir, f"{safe_name}_{h}.wav")
    mp3_path = os.path.join(cache_dir, f"{safe_name}_{h}.mp3")

    if os.path.exists(wav_path) and os.path.exists(mp3_path):
        logger.debug(f"Cache hit: {params.name}")
        return wav_path, mp3_path

    audio = synthesize(params)
    # Convert to 16-bit PCM
    pcm = (audio * 32767).astype(np.int16)
    wavfile.write(wav_path, SAMPLE_RATE, pcm)

    # Convert to MP3
    seg = AudioSegment.from_wav(wav_path)
    seg.export(mp3_path, format="mp3")

    logger.info(f"Generated and cached: {params.name} → {wav_path}, {mp3_path}")
    return wav_path, mp3_path


def get_cache_size(cache_dir: str = CACHE_DIR) -> int:
    """Return total size of cached files in bytes."""
    if not os.path.exists(cache_dir):
        return 0
    return sum(
        os.path.getsize(os.path.join(cache_dir, f))
        for f in os.listdir(cache_dir)
        if os.path.isfile(os.path.join(cache_dir, f))
    )


def clear_cache(cache_dir: str = CACHE_DIR) -> None:
    """Delete all files in the cache directory."""
    if not os.path.exists(cache_dir):
        return
    for f in os.listdir(cache_dir):
        fp = os.path.join(cache_dir, f)
        if os.path.isfile(fp):
            os.remove(fp)
    logger.info("Cache cleared")


def main():
    print("Hello from airplane-bell!")


if __name__ == "__main__":
    main()
