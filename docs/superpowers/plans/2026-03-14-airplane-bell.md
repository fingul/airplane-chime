# Airplane Cabin Bell Sound Generator — Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a web app that generates smooth airplane cabin bell sounds with 10 presets, a custom sound designer, WAV/MP3 download, and server-side caching.

**Architecture:** Single-file `main.py` with three layers — numpy-based sound engine, file-based cache, and NiceGUI web UI. A separate `test_main.py` covers the sound engine and cache logic.

**Tech Stack:** Python 3.11, uv, NiceGUI, loguru, numpy, scipy, pydub, ffmpeg

**Spec:** `docs/superpowers/specs/2026-03-14-airplane-bell-design.md`

---

## File Structure

| File | Responsibility |
|------|---------------|
| `main.py` | All application code: BellParams dataclass, synthesis functions, cache helpers, NiceGUI UI |
| `test_main.py` | Tests for sound engine and cache layer |
| `pyproject.toml` | Dependencies |
| `.gitignore` | Add `cache/` |

---

## Chunk 1: Project Setup + Sound Engine

### Task 1: Project setup — dependencies and gitignore

**Files:**
- Modify: `pyproject.toml`
- Modify: `.gitignore`

- [ ] **Step 1: Add dependencies to pyproject.toml**

```toml
[project]
name = "airplane-bell"
version = "0.1.0"
description = "Airplane cabin bell sound generator"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "nicegui>=2.0",
    "loguru",
    "numpy",
    "scipy",
    "pydub",
    "matplotlib",
]

[tool.pytest.ini_options]
testpaths = ["."]
```

- [ ] **Step 2: Add cache/ to .gitignore**

Append `cache/` to `.gitignore`.

- [ ] **Step 3: Run uv sync**

Run: `uv sync`
Expected: dependencies install successfully.

- [ ] **Step 4: Verify ffmpeg is available**

Run: `ffmpeg -version`
Expected: version output. If missing: `brew install ffmpeg`.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml .gitignore uv.lock .python-version
git commit -m "chore: add project dependencies"
```

---

### Task 2: BellParams dataclass

**Files:**
- Create: `test_main.py`
- Modify: `main.py`

- [ ] **Step 1: Write test for BellParams creation and defaults**

```python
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
```

- [ ] **Step 2: Run test — expect FAIL**

Run: `uv run pytest test_main.py -v`
Expected: ImportError — `BellParams` not defined.

- [ ] **Step 3: Implement BellParams in main.py**

```python
# main.py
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
```

- [ ] **Step 4: Run test — expect PASS**

Run: `uv run pytest test_main.py -v`
Expected: 2 tests pass.

- [ ] **Step 5: Commit**

```bash
git add main.py test_main.py
git commit -m "feat: add BellParams dataclass"
```

---

### Task 3: Single-strike synthesis (core sine + harmonics + ADSR)

**Files:**
- Modify: `test_main.py`
- Modify: `main.py`

- [ ] **Step 1: Write tests for single-strike synthesis**

```python
# append to test_main.py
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
```

- [ ] **Step 2: Run tests — expect FAIL**

Run: `uv run pytest test_main.py -v`
Expected: ImportError — `synthesize` not defined.

- [ ] **Step 3: Implement synthesize function**

```python
# append to main.py
import numpy as np


def _make_adsr_envelope(n_samples: int, attack: float, decay: float, sustain_level: float, release: float) -> np.ndarray:
    """Create an ADSR envelope array. Attack is linear, decay/release are exponential."""
    sr = SAMPLE_RATE
    attack_samples = int(attack * sr)
    decay_samples = int(decay * sr)
    release_samples = int(release * sr)
    sustain_samples = max(0, n_samples - attack_samples - decay_samples - release_samples)

    # Attack: linear ramp 0→1
    env_attack = np.linspace(0, 1, attack_samples, dtype=np.float32) if attack_samples > 0 else np.array([], dtype=np.float32)

    # Decay: exponential 1→sustain_level
    if decay_samples > 0:
        decay_curve = np.exp(-np.linspace(0, 5, decay_samples))
        env_decay = (sustain_level + (1.0 - sustain_level) * decay_curve).astype(np.float32)
    else:
        env_decay = np.array([], dtype=np.float32)

    # Sustain: constant
    env_sustain = np.full(sustain_samples, sustain_level, dtype=np.float32)

    # Release: exponential sustain_level→0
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
```

- [ ] **Step 4: Run tests — expect PASS**

Run: `uv run pytest test_main.py -v`
Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add main.py test_main.py
git commit -m "feat: implement bell synthesis engine"
```

---

### Task 4: Multi-strike and freq_sequence tests

**Files:**
- Modify: `test_main.py`

- [ ] **Step 1: Write tests for multi-strike and ascending/descending**

```python
# append to test_main.py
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
```

- [ ] **Step 2: Run tests — expect PASS**

Run: `uv run pytest test_main.py -v`
Expected: all tests pass (implementation already handles these cases).

- [ ] **Step 3: Commit**

```bash
git add test_main.py
git commit -m "test: add multi-strike and freq_sequence tests"
```

---

## Chunk 2: Presets + Cache Layer

### Task 5: Preset definitions

**Files:**
- Modify: `test_main.py`
- Modify: `main.py`

- [ ] **Step 1: Write test for presets**

```python
# append to test_main.py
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
```

- [ ] **Step 2: Run tests — expect FAIL**

Run: `uv run pytest test_main.py::test_presets_count -v`
Expected: ImportError — `PRESETS` not defined.

- [ ] **Step 3: Implement PRESETS list**

```python
# append to main.py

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
```

- [ ] **Step 4: Run tests — expect PASS**

Run: `uv run pytest test_main.py -v`
Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add main.py test_main.py
git commit -m "feat: add 10 bell preset definitions"
```

---

### Task 6: Cache layer

**Files:**
- Modify: `test_main.py`
- Modify: `main.py`

- [ ] **Step 1: Write tests for cache functions**

```python
# append to test_main.py
import os
import tempfile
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
```

- [ ] **Step 2: Run tests — expect FAIL**

Run: `uv run pytest test_main.py::test_generate_and_cache_creates_files -v`
Expected: ImportError — `generate_and_cache` not defined.

- [ ] **Step 3: Implement cache functions**

```python
# append to main.py
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import scipy.io.wavfile as wavfile
from pydub import AudioSegment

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
```

- [ ] **Step 4: Run tests — expect PASS**

Run: `uv run pytest test_main.py -v`
Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add main.py test_main.py
git commit -m "feat: implement file-based cache layer"
```

---

## Chunk 3: NiceGUI Web UI

### Task 7: Web UI — layout, preset list, and audio playback

**Files:**
- Modify: `main.py`

- [ ] **Step 1: Implement the NiceGUI app with preset list and playback**

This is UI code — tested manually by running the app.

```python
# append to main.py
from nicegui import ui, app


def create_ui():
    # Serve cached files
    os.makedirs(CACHE_DIR, exist_ok=True)
    app.add_static_files("/cache", CACHE_DIR)

    # State
    state = {"selected": None, "audio_element": None, "custom_wav": None, "custom_mp3": None}

    # Pre-generate all presets
    preset_paths: dict[str, tuple[str, str]] = {}
    for preset in PRESETS:
        wav, mp3 = generate_and_cache(preset)
        preset_paths[preset.name] = (wav, mp3)

    ui.label("Airplane Cabin Bell Generator").classes("text-3xl font-bold mb-4")

    with ui.row().classes("w-full gap-4"):
        # LEFT PANEL: Preset list
        with ui.column().classes("w-1/3"):
            ui.label("Presets").classes("text-xl font-semibold mb-2")
            preset_buttons: dict[str, ui.button] = {}

            for preset in PRESETS:
                def make_click(p=preset):
                    def on_click():
                        state["selected"] = p.name
                        wav_path, mp3_path = preset_paths[p.name]
                        fname = os.path.basename(wav_path)
                        # Update highlights
                        for name, btn in preset_buttons.items():
                            if name == p.name:
                                btn.classes(replace="bg-blue-100")
                            else:
                                btn.classes(replace="")
                        # Update audio player
                        if state["audio_element"]:
                            state["audio_element"].set_source(f"/cache/{fname}")
                        # Update waveform
                        update_waveform(p)
                    return on_click

                with ui.card().classes("w-full p-2 cursor-pointer") as card:
                    with ui.row().classes("items-center justify-between w-full"):
                        btn = ui.button(preset.name, on_click=make_click()).props("flat")
                        preset_buttons[preset.name] = btn
                        wav_p, mp3_p = preset_paths[preset.name]
                        with ui.row().classes("gap-1"):
                            ui.link("WAV", f"/cache/{os.path.basename(wav_p)}").classes("text-xs")
                            ui.link("MP3", f"/cache/{os.path.basename(mp3_p)}").classes("text-xs")

        # RIGHT PANEL: Waveform + audio player
        with ui.column().classes("w-2/3"):
            ui.label("Waveform").classes("text-xl font-semibold mb-2")
            waveform_plot = ui.image().classes("w-full h-48 border rounded")
            first_wav = os.path.basename(preset_paths[PRESETS[0].name][0])
            audio_el = ui.audio(src=f"/cache/{first_wav}").classes("w-full mt-2")
            audio_el.visible = False
            state["audio_element"] = audio_el

    def update_waveform(params: BellParams):
        """Generate and display a waveform image."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import io, base64

        audio_data = synthesize(params)
        # Downsample for display
        step = max(1, len(audio_data) // 2000)
        display_data = audio_data[::step]

        fig, ax = plt.subplots(figsize=(8, 2))
        ax.plot(display_data, color="#4A90D9", linewidth=0.5)
        ax.set_xlim(0, len(display_data))
        ax.set_ylim(-0.8, 0.8)
        ax.axis("off")
        fig.tight_layout(pad=0)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", transparent=True)
        plt.close(fig)
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode()
        waveform_plot.set_source(f"data:image/png;base64,{b64}")

        # Show and update audio
        wav_path, _ = generate_and_cache(params)
        fname = os.path.basename(wav_path)
        audio_el.set_source(f"/cache/{fname}")
        audio_el.set_visibility(True)


create_ui()
ui.run(title="Airplane Bell Generator", port=8080)
```

- [ ] **Step 2: Run the app and verify preset list + playback works**

Run: `uv run python main.py`
Expected: browser opens at localhost:8080, presets listed on left, clicking plays audio, waveform shows on right.

- [ ] **Step 3: Commit**

```bash
git add main.py
git commit -m "feat: add NiceGUI web UI with preset playback"
```

---

### Task 8: Web UI — custom sound designer

**Files:**
- Modify: `main.py`

- [ ] **Step 1: Add custom designer panel below the main layout**

Insert after the main row, before `create_ui()` closing and `ui.run()`:

```python
    # BOTTOM PANEL: Custom sound designer
    ui.separator().classes("my-4")
    ui.label("Custom Bell Designer").classes("text-xl font-semibold mb-2")

    BASE_AMPLITUDES = [0.3, 0.2, 0.15, 0.1, 0.08]

    with ui.row().classes("w-full gap-4 flex-wrap"):
        freq_slider = ui.slider(min=400, max=3000, value=1200, step=10).classes("w-48")
        ui.label().bind_text_from(freq_slider, "value", backward=lambda v: f"Frequency: {v} Hz")

        harmonics_slider = ui.slider(min=1, max=5, value=2, step=1).classes("w-48")
        ui.label().bind_text_from(harmonics_slider, "value", backward=lambda v: f"Harmonics: {v}")

        decay_slider = ui.slider(min=0.3, max=3.0, value=1.5, step=0.1).classes("w-48")
        ui.label().bind_text_from(decay_slider, "value", backward=lambda v: f"Decay: {v:.1f}s")

        brightness_slider = ui.slider(min=0.0, max=1.0, value=0.3, step=0.05).classes("w-48")
        ui.label().bind_text_from(brightness_slider, "value", backward=lambda v: f"Brightness: {v:.2f}")

        duration_slider = ui.slider(min=0.5, max=5.0, value=2.0, step=0.1).classes("w-48")
        ui.label().bind_text_from(duration_slider, "value", backward=lambda v: f"Duration: {v:.1f}s")

        strikes_slider = ui.slider(min=1, max=3, value=1, step=1).classes("w-48")
        ui.label().bind_text_from(strikes_slider, "value", backward=lambda v: f"Strikes: {v}")

    custom_status = ui.label("").classes("text-sm text-gray-500 mt-2")

    with ui.row().classes("gap-2 mt-2"):
        def on_generate():
            n_harmonics = int(harmonics_slider.value)
            brightness = brightness_slider.value
            harmonics = [(i + 2.0, brightness * BASE_AMPLITUDES[i]) for i in range(n_harmonics)]

            params = BellParams(
                name="Custom",
                base_freq=freq_slider.value,
                harmonics=harmonics,
                attack=0.01,
                decay=decay_slider.value,
                duration=duration_slider.value,
                strikes=int(strikes_slider.value),
                strike_interval=0.4,
            )
            wav_path, mp3_path = generate_and_cache(params)
            state["custom_wav"] = wav_path
            state["custom_mp3"] = mp3_path

            # Play and show waveform
            update_waveform(params)
            custom_status.set_text(f"Generated: {os.path.basename(wav_path)}")

        ui.button("Generate & Play", on_click=on_generate).props("color=primary")

        def on_download_wav():
            if state["custom_wav"]:
                ui.download(f"/cache/{os.path.basename(state['custom_wav'])}")

        def on_download_mp3():
            if state["custom_mp3"]:
                ui.download(f"/cache/{os.path.basename(state['custom_mp3'])}")

        ui.button("Download WAV", on_click=on_download_wav).props("outline")
        ui.button("Download MP3", on_click=on_download_mp3).props("outline")
```

- [ ] **Step 2: Run and verify custom designer works**

Run: `uv run python main.py`
Expected: sliders visible, Generate button synthesizes and plays, download buttons work.

- [ ] **Step 3: Commit**

```bash
git add main.py
git commit -m "feat: add custom bell designer with sliders"
```

---

### Task 9: Web UI — cache management footer

**Files:**
- Modify: `main.py`

- [ ] **Step 1: Add cache management footer**

Insert before `ui.run()`:

```python
    # FOOTER: Cache management
    ui.separator().classes("my-4")
    with ui.row().classes("items-center gap-4"):
        cache_size_label = ui.label("").classes("text-sm text-gray-500")

        def refresh_cache_size():
            size = get_cache_size()
            if size < 1024:
                cache_size_label.set_text(f"Cache: {size} B")
            elif size < 1024 * 1024:
                cache_size_label.set_text(f"Cache: {size / 1024:.1f} KB")
            else:
                cache_size_label.set_text(f"Cache: {size / (1024 * 1024):.1f} MB")

        refresh_cache_size()

        async def on_clear():
            with ui.dialog() as dialog, ui.card():
                ui.label("Clear all cached sound files?")
                with ui.row().classes("gap-2 mt-2"):
                    def confirm():
                        clear_cache()
                        refresh_cache_size()
                        dialog.close()
                        ui.notify("Cache cleared", type="positive")
                    ui.button("Yes, clear", on_click=confirm).props("color=negative")
                    ui.button("Cancel", on_click=dialog.close).props("outline")
            dialog.open()

        ui.button("Clear Cache", on_click=on_clear).props("outline color=negative")
```

- [ ] **Step 2: Run and verify cache footer**

Run: `uv run python main.py`
Expected: cache size displayed, Clear Cache button shows confirmation dialog, clearing works.

- [ ] **Step 3: Commit**

```bash
git add main.py
git commit -m "feat: add cache management footer"
```

---

## Chunk 4: Final Polish

### Task 10: Move inline imports to top-level and final cleanup

**Files:**
- Modify: `main.py`

- [ ] **Step 1: Reorganize main.py top-level imports**

The final top of `main.py` should look like this (replacing all scattered imports):

```python
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from dataclasses import asdict, dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io.wavfile as wavfile
from loguru import logger
from nicegui import app, ui
from pydub import AudioSegment
```

Remove all inline/local imports from `update_waveform` and other functions — they are now at the top.

- [ ] **Step 2: Run all tests**

Run: `uv run pytest test_main.py -v`
Expected: all tests pass.

- [ ] **Step 3: Run the app end-to-end**

Run: `uv run python main.py`
Expected: full app works — presets play, custom designer generates, downloads work, cache clears.

- [ ] **Step 4: Commit**

```bash
git add main.py
git commit -m "refactor: consolidate imports at top of main.py"
```

---

### Task 11: Run full test suite and manual verification

- [ ] **Step 1: Run all tests**

Run: `uv run pytest test_main.py -v`
Expected: all tests pass.

- [ ] **Step 2: Manual verification checklist**

- [ ] All 10 presets play correctly
- [ ] Waveform updates on preset selection
- [ ] WAV and MP3 download links work for presets
- [ ] Custom designer sliders respond
- [ ] Generate & Play creates and plays custom sound
- [ ] Custom WAV/MP3 download works
- [ ] Cache size updates after generating sounds
- [ ] Clear Cache with confirmation works
- [ ] App runs without errors in terminal

- [ ] **Step 3: Final commit with all files**

```bash
git add -A
git commit -m "feat: airplane cabin bell sound generator complete"
```
