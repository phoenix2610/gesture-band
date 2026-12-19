"""Singing mode: live pitch detection from the microphone.

The upper part of the screen is a scrolling pitch graph (your voice against the
note lines, coloured by how in-tune you are) with a tuner needle and note readout.
The bottom row holds hover-toggles:
  SYNTH     a synth voice follows your pitch
  AUTOTUNE  the synth snaps to the nearest note instead of following every wobble
  OCT DOWN  synth an octave below you
  +3RD/+5TH harmony voices a major third / fifth above you
Use headphones when any synth voice is on, or the mic will hear the speakers.
"""
import math
from collections import deque

import cv2
import numpy as np

from guitar_synth import midi_to_hz, note_name
from hand_tracker import INDEX_TIP
from instruments.base import Instrument
from instruments.ui import button_at, centered_text, row_of_buttons
from pitch import MicPitch
from synth_voice import ToneVoice

GX0, GX1, GY0, GY1 = 0.03, 0.97, 0.10, 0.62
SPAN = 20          # semitones visible in the graph
HISTORY_S = 6.0
TOGGLES = [("synth", "SYNTH", "y"), ("snap", "AUTOTUNE", "u"), ("octave", "OCT DOWN", "o"),
           ("third", "+3RD", "t"), ("fifth", "+5TH", "f")]
NATURAL = {0, 2, 4, 5, 7, 9, 11}


class Singing(Instrument):
    name = "Singing"
    help = "Sing! | hover the bottom buttons to toggle synth & harmony (keys y u o t f) | headphones for synth"

    MIN_CONF = 0.6

    def __init__(self, engine):
        self.engine = engine
        self.mic = None
        self.voices = {
            "lead": ToneVoice("soft", glide=0.04, attack=0.05),
            "third": ToneVoice("soft", pan=-0.4, glide=0.04, attack=0.05),
            "fifth": ToneVoice("soft", pan=0.4, glide=0.04, attack=0.05),
        }
        for v in self.voices.values():
            engine.add(v)
        self.on = {key: False for key, _, _ in TOGGLES}
        self.buttons = row_of_buttons([k for k, _, _ in TOGGLES], 0.10, 0.90, 0.70, 0.86)
        self.hovered = {}
        self.history = deque()
        self.recent = deque(maxlen=3)
        self.center = 60.0
        self.current = None    # (midi float, rms) of the latest voiced frame
        self.level = 0.0

    def activate(self):
        if self.mic is None:
            self.mic = MicPitch()

    def deactivate(self):
        if self.mic is not None:
            self.mic.close()
            self.mic = None
        for v in self.voices.values():
            v.set(amp=0.0)

    def close(self):
        self.deactivate()

    # ---------------------------------------------------------------- input
    def update(self, hands, t):
        seen = set()
        for hand in hands:
            seen.add(hand.label)
            x, y = float(hand.pts[INDEX_TIP, 0]), float(hand.pts[INDEX_TIP, 1])
            prev = self.hovered.get(hand.label)
            b = button_at(self.buttons, x, y, prev)
            if b is not None and b is not prev:
                self._toggle(b.payload)
            self.hovered[hand.label] = b
        for label in list(self.hovered):
            if label not in seen:
                del self.hovered[label]

        freq, conf, rms = self.mic.read() if self.mic else (0.0, 0.0, 0.0)
        self.level = rms
        midi = 69 + 12 * math.log2(freq / 440) if freq > 0 and conf >= self.MIN_CONF else None
        self.recent.append(midi)
        voiced = [m for m in self.recent if m is not None]
        if midi is not None and len(voiced) >= 2:
            midi = float(np.median(voiced))  # knock out single-frame octave slips
        self.current = (midi, rms) if midi is not None else None
        self.history.append((t, midi))
        while self.history and t - self.history[0][0] > HISTORY_S:
            self.history.popleft()
        if midi is not None:
            self.center += (midi - self.center) * 0.08

        self._steer_synth(midi, rms)

    def _steer_synth(self, midi, rms):
        if midi is None:
            for v in self.voices.values():
                v.set(amp=0.0)
            return
        base = float(round(midi)) if self.on["snap"] else midi
        if self.on["octave"]:
            base -= 12
        amp = float(np.clip((rms - 0.008) / 0.08, 0, 1)) ** 0.6
        self.voices["lead"].set(midi_to_hz(base), amp if self.on["synth"] else 0.0)
        self.voices["third"].set(midi_to_hz(base + 4), 0.7 * amp if self.on["third"] else 0.0)
        self.voices["fifth"].set(midi_to_hz(base + 7), 0.7 * amp if self.on["fifth"] else 0.0)

    def _toggle(self, key):
        self.on[key] = not self.on[key]

    def on_key(self, key):
        for name, _, k in TOGGLES:
            if key == ord(k):
                self._toggle(name)
                return True
        return False

    def on_click(self, x, y):
        b = button_at(self.buttons, x, y)
        if b:
            self._toggle(b.payload)

    def status(self):
        if self.mic is not None and self.mic.error:
            return "no microphone"
        if self.current is None:
            return "listening..."
        midi = self.current[0]
        return f"{note_name(int(round(midi)))} {100 * (midi - round(midi)):+.0f}c  {midi_to_hz(midi):.0f} Hz"

    # -------------------------------------------------------------- drawing
    def draw(self, frame, t):
        h, w = frame.shape[:2]
        accent = (40, 150, 255)

        def P(x, y):
            return int(x * w), int(y * h)

        lo = self.center - SPAN / 2

        def Y(m):
            return GY1 - (m - lo) / SPAN * (GY1 - GY0)

        overlay = frame.copy()
        cv2.rectangle(overlay, P(GX0, GY0), P(GX1, GY1), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # note lines
        for m in range(int(math.floor(lo)), int(math.ceil(lo + SPAN)) + 1):
            if not (GY0 <= Y(m) <= GY1):
                continue
            natural = m % 12 in NATURAL
            cv2.line(frame, P(GX0 + 0.04, Y(m)), P(GX1, Y(m)), (90, 90, 90) if natural else (50, 50, 50), 1)
            if natural:
                cv2.putText(frame, note_name(m), P(GX0 + 0.005, Y(m) + 0.008), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                            (220, 220, 220) if m % 12 == 0 else (150, 150, 150), 1, cv2.LINE_AA)

        # pitch trace, coloured by tuning
        prev = None
        for ti, m in self.history:
            if m is None:
                prev = None
                continue
            x = GX1 - (t - ti) / HISTORY_S * (GX1 - GX0 - 0.04)
            y = float(np.clip(Y(m), GY0, GY1))
            if prev is not None and ti - prev[0] < 0.2:
                cents = abs(m - round(m)) * 100
                color = (80, 220, 80) if cents < 15 else (60, 210, 230) if cents < 35 else (70, 70, 230)
                cv2.line(frame, P(prev[1], prev[2]), P(x, y), color, 3, cv2.LINE_AA)
            prev = (ti, x, y)

        # readout + tuner needle
        if self.mic is not None and self.mic.error:
            centered_text(frame, "Microphone unavailable: " + self.mic.error[:60], P(0.5, 0.36), 0.6, (80, 80, 255), 1)
        elif self.current is not None:
            midi = self.current[0]
            cents = 100 * (midi - round(midi))
            cv2.circle(frame, P(GX1 - 0.005, float(np.clip(Y(midi), GY0, GY1))), 7, (255, 255, 255), -1, cv2.LINE_AA)
            centered_text(frame, note_name(int(round(midi))), P(0.88, GY0 + 0.07), 1.6, (255, 255, 255), 3)
            centered_text(frame, f"{cents:+.0f} cents  {midi_to_hz(midi):.1f} Hz", P(0.88, GY0 + 0.14), 0.5, (220, 220, 220))
            tx0, tx1, ty = 0.35, 0.65, GY0 + 0.04
            cv2.line(frame, P(tx0, ty), P(tx1, ty), (150, 150, 150), 2)
            for c in (-50, -25, 0, 25, 50):
                cx = tx0 + (c + 50) / 100 * (tx1 - tx0)
                cv2.line(frame, P(cx, ty - 0.012), P(cx, ty + 0.012), (200, 200, 200) if c == 0 else (120, 120, 120), 2)
            nx = tx0 + (np.clip(cents, -50, 50) + 50) / 100 * (tx1 - tx0)
            ok = abs(cents) < 15
            cv2.line(frame, P(nx, ty - 0.03), P(nx, ty + 0.03), (80, 220, 80) if ok else (70, 70, 230), 4, cv2.LINE_AA)
        else:
            centered_text(frame, "sing or hum a note...", P(0.5, (GY0 + GY1) / 2), 0.8, (200, 200, 200), 2)

        # mic level
        lvl = float(np.clip(self.level / 0.15, 0, 1))
        cv2.rectangle(frame, P(GX0, GY1 + 0.01), P(GX0 + 0.15, GY1 + 0.025), (80, 80, 80), 1)
        cv2.rectangle(frame, P(GX0, GY1 + 0.01), P(GX0 + 0.15 * lvl, GY1 + 0.025), (80, 220, 80), -1)

        # toggle buttons
        labels = {k: (label, key) for k, label, key in TOGGLES}
        hovered = {id(b) for b in self.hovered.values() if b is not None}
        overlay = frame.copy()
        for b in self.buttons:
            cv2.rectangle(overlay, P(b.x0, b.y0), P(b.x1, b.y1), accent if self.on[b.payload] else (60, 50, 40), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        for b in self.buttons:
            rim = (255, 255, 255) if id(b) in hovered or self.on[b.payload] else (150, 150, 150)
            cv2.rectangle(frame, P(b.x0, b.y0), P(b.x1, b.y1), rim, 4 if id(b) in hovered else 2, cv2.LINE_AA)
            label, key = labels[b.payload]
            cx, cy = P(*b.center())
            centered_text(frame, label, (cx, cy - 8), 0.7, (255, 255, 255), 2)
            centered_text(frame, ("ON" if self.on[b.payload] else "off") + f"  [{key.upper()}]", (cx, cy + 22), 0.4, (220, 220, 220))
        if any(self.on[k] for k in ("synth", "third", "fifth")):
            centered_text(frame, "use headphones - the mic will hear the speakers", P(0.5, 0.67), 0.45, (60, 210, 230))
