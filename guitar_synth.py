"""Plucked-string synthesis (Karplus-Strong) for the air guitar."""
import numpy as np
from scipy.signal import butter, sosfilt

from audio_engine import SR

_rng = np.random.default_rng(3)

# standard tuning, low E -> high E (MIDI)
OPEN_STRINGS = [40, 45, 50, 55, 59, 64]
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_name(midi):
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def midi_to_hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def _sos(kind, freq, order=2):
    return butter(order, freq, btype=kind, fs=SR, output="sos")


_BODY = [(_sos("bandpass", [90, 130]), 0.5), (_sos("bandpass", [180, 260]), 0.35)]
_HIGHPASS = _sos("highpass", 70)
_MUTE_LP = _sos("lowpass", 1400)
_CAB_LP = _sos("lowpass", 4500, 4)


def pluck(midi, muted=False, drive=False):
    freq = midi_to_hz(midi)
    t60 = 0.12 if muted else 3.2
    dur = 0.35 if muted else 3.5
    length = int(dur * SR)

    # the 2-tap averaging filter adds half a sample of delay, so subtract it from the loop
    period = max(2, int(round(SR / freq - 0.5)))
    rho = 10 ** (-3 / (freq * t60))  # per-period loss for the requested ring time

    y = np.zeros(length)
    burst = _rng.uniform(-1, 1, period)
    pick = max(1, int(period * 0.13))  # picking ~1/8 along the string removes some harmonics
    burst[pick:] -= burst[:-pick] * 0.8
    y[:period] = burst

    # y[n] = rho * (y[n-P] + y[n-P-1]) / 2, computed one period at a time
    for start in range(period, length, period):
        end = min(start + period, length)
        a = y[start - period:end - period]
        b = y[start - period - 1:end - period - 1] if start > period else np.concatenate(([0.0], y[:end - period - 1]))
        y[start:end] = rho * 0.5 * (a + b)

    y = sosfilt(_HIGHPASS, y)
    if muted:
        y = sosfilt(_MUTE_LP, y)
    y = y + sum(sosfilt(sos, y) * mix for sos, mix in _BODY)
    if drive:
        y = y / (np.max(np.abs(y)) + 1e-9)
        y = sosfilt(_CAB_LP, np.tanh(7 * y))

    # short fade-out so truncated tails never click
    fade = int(0.02 * SR)
    y[-fade:] *= np.linspace(1, 0, fade)
    return (y / (np.max(np.abs(y)) + 1e-9) * 0.32).astype(np.float32)


class StringBank:
    """Caches rendered notes by (midi, muted, drive)."""

    def __init__(self):
        self._cache = {}

    def get(self, midi, muted=False, drive=False):
        key = (midi, muted, drive)
        if key not in self._cache:
            self._cache[key] = pluck(midi, muted, drive)
        return self._cache[key]

    def warm(self, notes):
        for midi in notes:
            for muted in (False, True):
                for drive in (False, True):
                    self.get(midi, muted, drive)
