"""Microphone pitch detection (YIN) for the singing mode."""
import threading

import numpy as np
import sounddevice as sd

from audio_engine import system_device


def yin(x, sr, fmin=70.0, fmax=1100.0, threshold=0.15):
    """Return (frequency Hz, confidence 0..1) of a mono frame, or (0, 0) if unvoiced.
    x must hold at least window + sr/fmin samples; the first half is the window."""
    x = x.astype(np.float64) - x.mean()
    w = len(x) // 2
    tau_max = min(int(sr / fmin), len(x) - w)
    tau_min = max(2, int(sr / fmax))
    n = w + tau_max
    seg = x[:n]

    # difference function d(tau) = sum_j (x[j] - x[j+tau])^2 = e0 + e_tau - 2 r(tau)
    energy = np.concatenate(([0.0], np.cumsum(seg * seg)))
    taus = np.arange(tau_max + 1)
    e_tau = energy[taus + w] - energy[taus]
    size = 1 << int(np.ceil(np.log2(n + w)))
    r = np.fft.irfft(np.conj(np.fft.rfft(x[:w], size)) * np.fft.rfft(seg, size), size)[:tau_max + 1]
    d = energy[w] + e_tau - 2 * r

    # cumulative mean normalised difference
    cmnd = np.ones_like(d)
    running = np.cumsum(d[1:])
    cmnd[1:] = d[1:] * taus[1:] / np.maximum(running, 1e-12)

    below = np.nonzero(cmnd[tau_min:] < threshold)[0]
    if len(below):
        tau = below[0] + tau_min
        while tau + 1 <= tau_max and cmnd[tau + 1] < cmnd[tau]:
            tau += 1
    else:
        tau = int(np.argmin(cmnd[tau_min:])) + tau_min
        if cmnd[tau] > 0.35:
            return 0.0, 0.0
    # parabolic interpolation around the dip
    if 0 < tau < tau_max:
        a, b, c = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
    else:
        shift = 0.0
    return sr / (tau + shift), float(np.clip(1 - cmnd[tau], 0, 1))


class MicPitch:
    """Runs YIN on the live microphone every `hop` samples (on the audio thread)."""

    def __init__(self, sr=44100, window=2048, hop=512, device=None, gate_rms=0.008):
        self.sr = sr
        self.gate_rms = gate_rms
        self._buf = np.zeros(window, np.float32)
        self._lock = threading.Lock()
        self.freq, self.conf, self.rms = 0.0, 0.0, 0.0
        self.error = None
        try:
            self.stream = sd.InputStream(samplerate=sr, channels=1, blocksize=hop, dtype="float32",
                                         device=device if device is not None else system_device("input"),
                                         callback=self._callback)
            self.stream.start()
        except Exception as e:  # no mic / permission problem: keep the mode usable
            self.stream, self.error = None, str(e)

    def _callback(self, indata, frames, time_info, status):
        x = indata[:, 0]
        buf = np.concatenate([self._buf[frames:], x])
        self._buf = buf
        rms = float(np.sqrt(np.mean(buf[-1024:] ** 2)))
        freq, conf = yin(buf, self.sr) if rms > self.gate_rms else (0.0, 0.0)
        with self._lock:
            self.freq, self.conf, self.rms = freq, conf, rms

    def read(self):
        with self._lock:
            return self.freq, self.conf, self.rms

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
