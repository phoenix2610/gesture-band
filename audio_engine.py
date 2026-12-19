"""Low-latency stereo mixer built on sounddevice.

Every sound is a Voice with a render(frames) method, so one-shot samples
(drums) and continuously synthesised voices (violin, singing later) share
the same mixer.
"""
import threading

import numpy as np
import sounddevice as sd

SR = 44100


class Voice:
    """Base voice. render() returns a (frames,) float32 block, or None when finished."""

    tag = None
    pan = 0.0  # -1 = left, +1 = right
    persistent = False  # continuous voices (violin, singing synth) are never evicted

    def render(self, frames):
        raise NotImplementedError

    def release(self, fade_frames=256):
        """Stop soon with a short fade (used for choke groups)."""


class SampleVoice(Voice):
    def __init__(self, buf, gain=1.0, pan=0.0, tag=None, delay=0):
        self.buf = buf
        self.pos = -int(delay)  # negative = samples of silence before the sound starts
        self.gain = gain
        self.pan = pan
        self.tag = tag

    def render(self, frames):
        if self.pos >= len(self.buf):
            return None
        start, self.pos = self.pos, self.pos + frames
        lead = min(frames, max(0, -start))
        chunk = self.buf[max(start, 0):max(self.pos, 0)]
        out = np.zeros(frames, np.float32)
        out[lead:lead + len(chunk)] = chunk
        return out * self.gain

    def release(self, fade_frames=256):
        if self.pos <= 0:  # not started yet: just drop it
            self.buf = self.buf[:0]
            self.pos = 0
            return
        end = min(len(self.buf), self.pos + fade_frames)
        tail = self.buf[self.pos:end] * np.linspace(1.0, 0.0, end - self.pos, dtype=np.float32)
        self.buf = np.concatenate([self.buf[:self.pos], tail])


def system_device(kind="output"):
    """PortAudio's ALSA default is often a raw hw device (e.g. HDMI). Prefer the
    sound server so audio follows the desktop's chosen output/input (speakers, Bluetooth...)."""
    key = "max_output_channels" if kind == "output" else "max_input_channels"
    devices = sd.query_devices()
    for wanted in ("pipewire", "pulse", "default"):
        for i, d in enumerate(devices):
            if d["name"] == wanted and d[key] >= 1:
                return i
    return None


class AudioEngine:
    def __init__(self, sr=SR, blocksize=256, device=None, max_voices=48):
        self.sr = sr
        self.max_voices = max_voices
        self.master = 0.9
        self._voices = []
        self._lock = threading.Lock()
        if device is None:
            device = system_device("output")
        self.device_name = sd.query_devices(device if device is not None else sd.default.device[1])["name"]
        self.stream = sd.OutputStream(
            samplerate=sr, channels=2, dtype="float32", blocksize=blocksize,
            latency="low", device=device, callback=self._callback,
        )

    def start(self):
        self.stream.start()

    def stop(self):
        self.stream.stop()
        self.stream.close()

    @property
    def latency_ms(self):
        return self.stream.latency * 1000

    def add(self, voice, choke=()):
        with self._lock:
            if choke:
                for v in self._voices:
                    if v.tag in choke:
                        v.release()
            self._voices.append(voice)
            if len(self._voices) > self.max_voices:
                for i, v in enumerate(self._voices):
                    if not v.persistent:
                        del self._voices[i]
                        break

    def release(self, tags, fade=0.15):
        """Fade out every voice whose tag is in tags (e.g. a piano key being let go)."""
        with self._lock:
            for v in self._voices:
                if v.tag in tags:
                    v.release(int(fade * self.sr))

    def play(self, buf, gain=1.0, pan=0.0, tag=None, choke=(), delay=0.0):
        """delay is in seconds - used to keep the real spacing between strings in a strum."""
        self.add(SampleVoice(buf, gain, pan, tag, delay * self.sr), choke)

    def _callback(self, outdata, frames, time_info, status):
        left = np.zeros(frames, np.float32)
        right = np.zeros(frames, np.float32)
        with self._lock:
            alive = []
            for v in self._voices:
                block = v.render(frames)
                if block is None:
                    continue
                # constant-power pan
                angle = (v.pan + 1.0) * np.pi / 4
                left += block * np.cos(angle)
                right += block * np.sin(angle)
                alive.append(v)
            self._voices = alive
        outdata[:, 0] = np.tanh(left * self.master)
        outdata[:, 1] = np.tanh(right * self.master)
