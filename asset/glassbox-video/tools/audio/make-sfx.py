#!/usr/bin/env python3
"""Synthesize the cut's sound effects in code, so no downloaded effect needs a licence.

Writes public/sfx/{thump,click,whoosh}.wav (48 kHz mono, gitignored). Each file is normalized to its
own sample-peak level; the film places them and the mix keeps the music's true peak under -1 dBTP.

Usage: .venv/bin/python tools/audio/make-sfx.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 48_000
OUT_DIR = Path(__file__).resolve().parents[2] / "public" / "sfx"
SEED = 7
# Peak levels in dBFS: the thump is felt under the music, clicks sit around -24 dB (film-style),
# the whoosh between.
THUMP_PEAK_DB = -14.0
CLICK_PEAK_DB = -24.0
WHOOSH_PEAK_DB = -20.0
FADE_EDGE_S = 0.003


def seconds(duration: float) -> np.ndarray:
    return np.arange(int(duration * SAMPLE_RATE)) / SAMPLE_RATE


def one_pole_lowpass(signal: np.ndarray, cutoff_hz: np.ndarray | float) -> np.ndarray:
    """A first-order low-pass whose cutoff may change per sample (used to sweep the whoosh)."""
    cutoff = np.broadcast_to(np.asarray(cutoff_hz, dtype=float), signal.shape)
    alpha = 1.0 - np.exp(-2.0 * np.pi * cutoff / SAMPLE_RATE)
    out = np.empty_like(signal)
    state = 0.0
    for i, (x, a) in enumerate(zip(signal, alpha, strict=True)):
        state += a * (x - state)
        out[i] = state
    return out


def to_peak(signal: np.ndarray, peak_db: float) -> np.ndarray:
    """Scale to a sample peak in dBFS and soften both edges so nothing clicks by accident."""
    edge = int(FADE_EDGE_S * SAMPLE_RATE)
    ramp = np.ones_like(signal)
    ramp[:edge] = np.linspace(0.0, 1.0, edge)
    ramp[-edge:] = np.linspace(1.0, 0.0, edge)
    shaped = signal * ramp
    return shaped / np.max(np.abs(shaped)) * 10 ** (peak_db / 20)


def thump() -> np.ndarray:
    """A soft low drum: a sine falling from 110 Hz to 48 Hz with a short exponential decay."""
    t = seconds(0.6)
    frequency = 48 + 62 * np.exp(-t / 0.05)
    phase = 2 * np.pi * np.cumsum(frequency) / SAMPLE_RATE
    return to_peak(np.sin(phase) * np.exp(-t / 0.16), THUMP_PEAK_DB)


def click(rng: np.random.Generator) -> np.ndarray:
    """A short, dull tick: a 4 ms noise burst through a 3 kHz low-pass plus a faint 1.8 kHz ping."""
    t = seconds(0.05)
    noise = one_pole_lowpass(rng.standard_normal(t.size), 3000.0) * np.exp(-t / 0.004)
    ping = 0.35 * np.sin(2 * np.pi * 1800 * t) * np.exp(-t / 0.01)
    return to_peak(noise + ping, CLICK_PEAK_DB)


def whoosh(rng: np.random.Generator) -> np.ndarray:
    """Air that swells and falls over 0.9 s, its brightness swept up then down with the swell."""
    t = seconds(0.9)
    swell = np.sin(np.pi * t / t[-1]) ** 2
    cutoff = 300 + 2700 * swell
    air = one_pole_lowpass(rng.standard_normal(t.size), cutoff)
    return to_peak(air * swell, WHOOSH_PEAK_DB)


def main() -> None:
    rng = np.random.default_rng(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, signal in {"thump": thump(), "click": click(rng), "whoosh": whoosh(rng)}.items():
        path = OUT_DIR / f"{name}.wav"
        sf.write(path, signal.astype(np.float32), SAMPLE_RATE, subtype="PCM_24")
        print(path, f"{20 * np.log10(np.max(np.abs(signal))):.1f} dBFS peak")


if __name__ == "__main__":
    main()
