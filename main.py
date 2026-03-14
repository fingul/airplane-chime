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
        audio_el.visible = True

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


if __name__ in {"__main__", "__mp_main__"}:
    create_ui()
    ui.run(title="Airplane Bell Generator", port=8080)
