"""Synthesised drum kit (no sample files needed).

Drop a WAV named after a pad (e.g. sounds/drums/snare.wav) to override a sound.
"""
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt

from audio_engine import SR

_rng = np.random.default_rng(7)


def _t(dur):
    return np.arange(int(dur * SR)) / SR


def _noise(n):
    return _rng.uniform(-1, 1, n)


def _filt(x, kind, freq, order=4):
    sos = butter(order, freq, btype=kind, fs=SR, output="sos")
    return sosfilt(sos, x)


def _norm(x, peak=0.9):
    return (x / (np.max(np.abs(x)) + 1e-9) * peak).astype(np.float32)


def _metallic(t, base=1.0):
    """TR-808 style cymbal: six detuned square waves."""
    freqs = np.array([205.3, 304.4, 369.6, 522.7, 540.0, 800.0]) * base
    return sum(np.sign(np.sin(2 * np.pi * f * t)) for f in freqs)


def kick():
    t = _t(0.6)
    freq = 45 + 120 * np.exp(-t / 0.03)
    body = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t / 0.2)
    click = _filt(_noise(len(t)), "lowpass", 4000) * np.exp(-t / 0.004)
    return _norm(body + 0.4 * click, 0.95)


def snare():
    t = _t(0.35)
    drop = 1 + 0.15 * np.exp(-t / 0.01)
    tone = (np.sin(2 * np.pi * 185 * drop * t) + 0.5 * np.sin(2 * np.pi * 330 * drop * t)) * np.exp(-t / 0.05)
    rattle = _filt(_noise(len(t)), "bandpass", [1200, 9000]) * np.exp(-t / 0.1)
    return _norm(0.5 * tone + 1.0 * rattle, 0.85)


def hihat(open_=False):
    t = _t(0.5 if open_ else 0.12)
    decay = 0.18 if open_ else 0.03
    x = _metallic(t) * 0.6 + _noise(len(t)) * 0.5
    x = _filt(x, "highpass", 7000) * np.exp(-t / decay)
    return _norm(x, 0.5)


def tom(freq):
    t = _t(0.7)
    f = freq * (1 + 0.5 * np.exp(-t / 0.04))
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.28)
    hit = _filt(_noise(len(t)), "bandpass", [freq * 2, freq * 12]) * np.exp(-t / 0.02)
    return _norm(body + 0.3 * hit, 0.8)


def crash():
    t = _t(2.2)
    x = _metallic(t, 1.3) * 0.5 + _noise(len(t))
    x = _filt(x, "highpass", 4000) * np.exp(-t / 0.7)
    attack = _filt(_noise(len(t)), "bandpass", [2000, 8000]) * np.exp(-t / 0.03)
    return _norm(x + attack, 0.6)


def ride():
    t = _t(1.6)
    x = _filt(_metallic(t, 1.8) * 0.8 + _noise(len(t)) * 0.3, "highpass", 5000) * np.exp(-t / 0.5)
    bell = sum(np.sin(2 * np.pi * f * t) for f in (2350, 3170, 4400)) * np.exp(-t / 0.35)
    return _norm(x + 0.25 * bell, 0.5)


SYNTHS = {
    "kick": kick,
    "snare": snare,
    "hihat": hihat,
    "hihat_open": lambda: hihat(open_=True),
    "tom1": lambda: tom(210),
    "tom2": lambda: tom(160),
    "floor": lambda: tom(105),
    "crash": crash,
    "ride": ride,
}


def _load_wav(path):
    sr, data = wavfile.read(path)
    if data.dtype.kind == "i":
        data = data / float(np.iinfo(data.dtype).max)
    elif data.dtype.kind == "u":
        data = (data / float(np.iinfo(data.dtype).max)) * 2 - 1
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SR:
        data = resample_poly(data, SR, sr)
    return data.astype(np.float32)


def build_kit(sample_dir="sounds/drums"):
    sample_dir = Path(sample_dir)
    kit = {}
    for name, synth in SYNTHS.items():
        wav = sample_dir / f"{name}.wav"
        kit[name] = _load_wav(wav) if wav.exists() else synth()
    return kit
