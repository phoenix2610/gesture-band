"""Additive piano tone: slightly stretched (inharmonic) partials, two detuned strings
per note, a two-stage decay (fast "prompt" sound, slow "aftersound") and a hammer thump."""
import threading

import numpy as np
from scipy.signal import butter, sosfilt

from audio_engine import SR
from guitar_synth import midi_to_hz

_rng = np.random.default_rng(11)
_HAMMER_LP = butter(2, 1800, btype="lowpass", fs=SR, output="sos")


def piano_note(midi, dur=3.0):
    f = midi_to_hz(midi)
    t = (np.arange(int(dur * SR)) / SR).astype(np.float32)
    y = np.zeros_like(t)
    inharm = 0.0004
    sustain = float(np.clip(3.5 * (261.6 / f) ** 0.6, 0.8, 8.0))  # low notes ring longer
    for n in range(1, min(14, int(9000 / f)) + 1):
        fn = n * f * np.sqrt(1 + inharm * n * n)
        amp = n ** -1.1 * np.exp(-0.06 * n)
        slow = sustain / (1 + 0.25 * (n - 1))
        env = 0.6 * np.exp(-t / (slow * 0.18)) + 0.4 * np.exp(-t / slow)
        for detune in (-0.0007, 0.0007):  # two strings per note -> gentle beating
            y += 0.5 * amp * env * np.sin(2 * np.pi * fn * (1 + detune) * t + _rng.uniform(0, 2 * np.pi))
    y *= 1 - np.exp(-t / 0.002)
    hammer = sosfilt(_HAMMER_LP, _rng.uniform(-1, 1, len(t))) * np.exp(-t / 0.01)
    y = y + 0.4 * hammer.astype(np.float32)
    fade = int(0.05 * SR)
    y[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return (y / (np.max(np.abs(y)) + 1e-9) * 0.35).astype(np.float32)


class PianoBank:
    """Caches rendered notes; warm() fills the cache on a background thread."""

    def __init__(self):
        self._cache = {}
        self._lock = threading.Lock()

    def get(self, midi):
        with self._lock:
            buf = self._cache.get(midi)
        if buf is None:
            buf = piano_note(midi)
            with self._lock:
                self._cache[midi] = buf
        return buf

    def warm(self, notes):
        threading.Thread(target=lambda: [self.get(m) for m in notes], daemon=True).start()
