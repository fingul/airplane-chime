# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Airplane cabin bell sound generator with a NiceGUI web interface. Generates smooth, noticeable chime sounds (not harsh/sharp) with multiple variations. All sounds are generated programmatically via numpy/scipy and cached as WAV/MP3 files on the server.

## Commands

- `uv sync` — install dependencies
- `uv run python main.py` — start the web UI (NiceGUI, default port 8080)
- System requirement: `ffmpeg` must be installed for MP3 conversion

## Stack

- **Python 3.11**, managed with **uv**
- **NiceGUI** — web UI framework
- **loguru** — logging
- **numpy** — sound synthesis (sine waves, envelopes, harmonics)
- **scipy** — WAV file writing (`scipy.io.wavfile`)
- **pydub** — MP3 conversion (requires system ffmpeg)

## Architecture

- `main.py` — single-file application with three layers:
  1. **Sound engine** — numpy synthesis with BellParams dataclass (frequency, harmonics, ADSR envelope, strikes)
  2. **Cache layer** — generated WAV/MP3 saved to `cache/` directory, keyed by MD5 of params
  3. **Web UI** — NiceGUI single-page app: preset list (left), waveform display (right), custom designer (bottom)
- Audio served via NiceGUI static file routes from `cache/`
