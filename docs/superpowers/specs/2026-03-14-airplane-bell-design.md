# Airplane Cabin Bell Sound Generator — Design Spec

## Goal

A web application that generates smooth, noticeable airplane cabin bell sounds programmatically. Users can play preset variations, customize parameters, and download sounds in WAV/MP3. Generated files are cached on the server and clearable from the UI.

## Stack

- Python 3.11, managed with uv
- NiceGUI — web UI
- loguru — logging
- numpy — sound synthesis
- scipy — WAV file writing (`scipy.io.wavfile`)
- pydub — MP3 conversion (requires system `ffmpeg`)

## Architecture

Single-file `main.py` with three logical layers:

### 1. Sound Engine

Numpy-based synthesis. Each bell is defined by a parameter dataclass:

```python
@dataclass
class BellParams:
    name: str
    base_freq: float                       # Hz, range 400-3000
    harmonics: list[tuple[float, float]]   # (ratio, amplitude) pairs, e.g. [(2.0, 0.15), (3.0, 0.08)]
    attack: float                          # seconds, typically 0.005-0.02
    decay: float                           # seconds, typically 0.3-3.0
    sustain_level: float = 0.0             # 0-1, default 0.0 (fully percussive)
    release: float = 0.5                   # seconds
    duration: float = 2.0                  # total waveform length in seconds (see Duration Rules below)
    strikes: int = 1                       # number of strikes (1-3)
    strike_interval: float = 0.4           # seconds between strike onsets
    freq_sequence: list[float] | None = None  # for ascending/descending; overrides base_freq per strike
    extra_fundamentals: list[float] | None = None  # simultaneous additional fundamentals (for Dual Tone)
```

**Duration rules:**
- `duration` is the **total waveform length** in seconds.
- For multi-strike: each strike's ADSR envelope plays within the total duration. Strike onsets are at `t=0`, `t=strike_interval`, `t=2*strike_interval`, etc. Each strike's envelope runs from its onset until it naturally decays or the total duration ends, whichever comes first.
- The implementer must ensure `(strikes - 1) * strike_interval + attack + decay < duration` for all presets.

**freq_sequence rules:**
- When `freq_sequence` is set, it provides one frequency per strike. `strikes` must equal `len(freq_sequence)`.
- `base_freq` is ignored when `freq_sequence` is active.
- Each entry in `freq_sequence` gets its own full ADSR envelope starting at the corresponding strike onset.

**extra_fundamentals rules:**
- When set, each extra fundamental is synthesized as an independent sine (with its own harmonics derived from the same `harmonics` ratios) and summed with the base tone.
- Used for Preset 9 (Dual Tone): `base_freq=1000, extra_fundamentals=[1500]`.

**Synthesis pipeline:**
1. For each strike (or each entry in `freq_sequence`):
   a. Generate sine wave at the strike's frequency
   b. For each `(ratio, amp)` in `harmonics`, add `amp * sin(2π * freq * ratio * t)`
   c. If `extra_fundamentals` is set, repeat (a-b) for each extra fundamental and sum
   d. Apply ADSR envelope (sharp attack, exponential decay, sustain level, release)
2. Overlay all strikes into a single buffer of length `duration * sample_rate`
3. Normalize to -3dB headroom (peak amplitude = 0.707)
4. Output: float32 numpy array at 44100 Hz sample rate

### 2. Cache Layer

- Directory: `cache/` (gitignored)
- Filenames: `{name}_{hash}.wav` and `{name}_{hash}.mp3`
- Hash: MD5 of JSON-serialized `BellParams` — identical params reuse cached files
- WAV written with `scipy.io.wavfile.write()` (16-bit PCM)
- MP3 converted with `pydub.AudioSegment.from_wav().export(format="mp3")`
- "Clear Cache" deletes all files in `cache/`

### 3. Web UI (NiceGUI)

**Audio playback mechanism:** Serve cached WAV/MP3 files via NiceGUI's `app.add_static_files('/cache', 'cache')`. Use `ui.audio(src='/cache/filename.wav')` for playback. Download buttons link directly to the static file URLs.

Single page, three-panel layout:

**Left panel — Preset list:**
- 10 preset buttons, each showing name
- Click to select (highlights), auto-plays
- Play and Download (WAV/MP3) buttons per preset

**Right panel — Waveform display:**
- Simple line plot of the selected sound's waveform/envelope using `ui.pyplot` or `ui.chart`
- Updates when a preset is selected or custom sound is generated

**Bottom panel — Custom sound designer:**
- Sliders:
  - Base frequency: 400-3000 Hz (default 1200)
  - Harmonics count: 1-5 (default 2) — number of harmonic partials to add
  - Decay time: 0.3-3.0s (default 1.5)
  - Brightness: 0.0-1.0 (default 0.3) — scales all harmonic amplitudes. At 0.0, harmonics are silent. At 1.0, harmonics are at their ratio-based maximum (0.3 for 2nd, 0.2 for 3rd, 0.15 for 4th, 0.1 for 5th). The mapping: `amplitude[i] = brightness * base_amplitude[i]` where `base_amplitude = [0.3, 0.2, 0.15, 0.1, 0.08]`.
  - Duration: 0.5-5.0s (default 2.0)
  - Strikes: 1-3 (default 1)
- `sustain_level` fixed at 0.0 for custom sounds (bells are fully percussive)
- "Generate" button to synthesize and preview
- Play and Download buttons for the custom sound

**Footer:**
- "Clear Cache" button with confirmation dialog
- Cache size display (sum of file sizes in `cache/`)

## Preset Definitions

| # | Name | base_freq | harmonics | decay | strikes | strike_interval | freq_sequence | extra_fundamentals | Notes |
|---|------|-----------|-----------|-------|---------|-----------------|---------------|-------------------|-------|
| 1 | Single Ding | 1200 | [(2.0, 0.15), (3.0, 0.08)] | 1.5 | 1 | — | — | — | Classic cabin bell |
| 2 | Double Ding | 1200 | [(2.0, 0.15), (3.0, 0.08)] | 1.2 | 2 | 0.4 | — | — | Two quick strikes |
| 3 | Low Chime | 700 | [(2.0, 0.20), (3.0, 0.12)] | 2.0 | 1 | — | — | — | Warm, deep |
| 4 | High Chime | 2000 | [(2.0, 0.10)] | 1.0 | 1 | — | — | — | Bright, clear |
| 5 | Ascending | 900 | [(2.0, 0.15), (3.0, 0.08)] | 1.2 | 2 | 0.5 | [900, 1200] | — | Two tones going up |
| 6 | Descending | 1200 | [(2.0, 0.15), (3.0, 0.08)] | 1.2 | 2 | 0.5 | [1200, 900] | — | Two tones going down |
| 7 | Triple Chime | 1000 | [(2.0, 0.12), (3.0, 0.06)] | 1.0 | 3 | 0.4 | — | — | Three gentle strikes |
| 8 | Soft Gong | 600 | [(2.0, 0.25), (3.0, 0.15), (4.0, 0.10)] | 3.0 | 1 | — | — | — | Rich, long sustain |
| 9 | Dual Tone | 1000 | [(2.0, 0.08)] | 1.5 | 1 | — | — | [1500] | Two simultaneous freqs |
| 10 | Crystal Bell | 2500 | [(2.0, 0.05)] | 1.8 | 1 | — | — | — | Pure, minimal harmonics |

All presets use: `attack=0.01`, `sustain_level=0.0`, `release=0.5`, `duration` calculated as `max(2.0, (strikes-1)*strike_interval + decay + release + 0.2)`.

## Sound Design Constraints

- All synthesis uses sine waves only (no square/saw/noise)
- Harmonics kept at low amplitudes (0.05-0.30 relative to fundamental) for smoothness
- Attack always short (5-20ms) for bell-like character
- Frequencies in 400-3000 Hz range (human ear sensitivity sweet spot)
- Final output normalized to -3dB headroom (peak = 0.707)

## File Structure

```
airplane_bell/
├── main.py          # All application code
├── cache/           # Generated sound files (gitignored)
├── pyproject.toml
├── CLAUDE.md
└── docs/superpowers/specs/
    └── 2026-03-14-airplane-bell-design.md
```

## Dependencies (pyproject.toml)

```
nicegui, loguru, numpy, scipy, pydub
```

System requirement: `ffmpeg` for MP3 conversion.
