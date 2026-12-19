"""Continuous (sustained) synth voice: pitch and loudness are steered live from the
video loop, the audio callback glides smoothly between the targets."""
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from audio_engine import SR, Voice


def _bandpass(lo, hi):
    return butter(2, [lo, hi], btype="bandpass", fs=SR, output="sos")


class ToneVoice(Voice):
    """timbre "bowed": band-limited sawtooth through violin body resonances.
    timbre "soft":  a few sine harmonics, a gentle flute/organ-like tone."""

    persistent = True

    def __init__(self, timbre="bowed", pan=0.0, glide=0.03, attack=0.06, vibrato_cents=0.0):
        self.timbre = timbre
        self.pan = pan
        self.glide = glide          # seconds to (mostly) reach a new pitch
        self.attack = attack        # seconds to (mostly) reach a new loudness
        self.vibrato_cents = vibrato_cents
        self.target_freq = 440.0
        self.target_amp = 0.0
        self._freq = 440.0
        self._amp = 0.0
        self._phase = 0.0
        self._vib_phase = 0.0
        self._rng = np.random.default_rng()
        if timbre == "bowed":
            # (filter, mix): main air/wood resonances plus the bright "bridge hill"
            self._filters = [(_bandpass(250, 320), 1.2), (_bandpass(420, 560), 0.8),
                             (_bandpass(2200, 3600), 0.9)]
            self._lowpass = butter(2, 7000, btype="lowpass", fs=SR, output="sos")
        else:
            self._filters = []
            self._lowpass = butter(2, 3000, btype="lowpass", fs=SR, output="sos")
        self._zi = [sosfilt_zi(f) * 0 for f, _ in self._filters]
        self._lp_zi = sosfilt_zi(self._lowpass) * 0

    def set(self, freq=None, amp=None):
        if freq is not None:
            self.target_freq = float(freq)
        if amp is not None:
            self.target_amp = float(np.clip(amp, 0.0, 1.0))

    def render(self, frames):
        dur = frames / SR
        # exponential approach towards the targets, ramped linearly inside the block
        f0 = self._freq
        self._freq += (self.target_freq - self._freq) * (1 - np.exp(-dur / self.glide))
        a0 = self._amp
        self._amp += (self.target_amp - self._amp) * (1 - np.exp(-dur / self.attack))
        if a0 < 1e-4 and self._amp < 1e-4:
            return np.zeros(frames, np.float32)

        freq = np.linspace(f0, self._freq, frames, endpoint=False)
        if self.vibrato_cents:
            vib = self._vib_phase + 2 * np.pi * 5.5 * np.arange(frames) / SR
            self._vib_phase = (vib[-1] + 2 * np.pi * 5.5 / SR) % (2 * np.pi)
            freq = freq * 2 ** (self.vibrato_cents * np.sin(vib) / 1200)
        inc = freq / SR
        phase = (self._phase + np.cumsum(inc)) % 1.0
        self._phase = phase[-1]

        if self.timbre == "bowed":
            x = _polyblep_saw(phase, inc)
            x = x + 0.04 * self._rng.uniform(-1, 1, frames)  # bow hair noise
            y = 0.35 * x
            for i, (sos, mix) in enumerate(self._filters):
                band, self._zi[i] = sosfilt(sos, x, zi=self._zi[i])
                y = y + mix * band
        else:
            w = 2 * np.pi * phase
            y = np.sin(w) + 0.3 * np.sin(2 * w) + 0.12 * np.sin(3 * w)
        y, self._lp_zi = sosfilt(self._lowpass, y, zi=self._lp_zi)
        amp = np.linspace(a0, self._amp, frames, endpoint=False)
        return (0.3 * amp * y).astype(np.float32)


def _polyblep_saw(phase, inc):
    """Sawtooth with polyBLEP smoothing at the wrap, so high notes don't alias harshly."""
    saw = 2 * phase - 1
    dt = np.maximum(inc, 1e-9)
    lo = phase < dt
    t = phase[lo] / dt[lo]
    saw[lo] -= t + t - t * t - 1
    hi = phase > 1 - dt
    t = (phase[hi] - 1) / dt[hi]
    saw[hi] -= t * t + t + t + 1
    return saw
