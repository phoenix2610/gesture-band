"""Air violin.

Bottom-left: the fingerboard - four strings (G D A E), each a strip of 13 note
positions from the open string up one octave. The fingertip on it sets the pitch
(snapped to the nearest note, or fully continuous so you can slide and do vibrato).
Bottom-right: the bowing area. Moving a hand sideways through it is bowing: bow
speed is loudness, so the note sustains as long as you keep bowing, and swells /
fades with how fast you move. The note stays on the last fingered position when
the left hand lifts off.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from guitar_synth import midi_to_hz, note_name
from hand_tracker import INDEX_TIP
from instruments.base import Instrument
from instruments.ui import centered_text
from synth_voice import ToneVoice

STRINGS = [55, 62, 69, 76]  # G3 D4 A4 E5, lowest on top like the guitar
POSITIONS = 13              # open string + 12 semitones
BOARD_X0, BOARD_X1, BOARD_Y0, BOARD_Y1 = 0.03, 0.46, 0.52, 0.86
BOW_X0, BOW_X1, BOW_Y0, BOW_Y1 = 0.56, 0.97, 0.52, 0.86
NATURAL = {0, 2, 4, 5, 7, 9, 11}


@dataclass
class BowHand:
    x: float = 0.0
    y: float = 0.0
    t: float = -1.0
    speed: float = 0.0    # smoothed sideways speed, frame widths per second
    trail: list = None


class Violin(Instrument):
    name = "Violin"
    help = "Finger a note on the board (left) | bow sideways through the right area | c continuous pitch | click board to pick a note"

    BOW_MIN = 0.10      # frame widths / s below which the bow isn't sounding (above hand jitter)
    BOW_FULL = 1.0      # speed for full loudness
    SMOOTH = 0.5

    def __init__(self, engine):
        self.engine = engine
        self.voice = ToneVoice("bowed", glide=0.035, attack=0.07, vibrato_cents=8)
        engine.add(self.voice)
        self.string = 2
        self.position = 0.0       # semitones above the open string (float in continuous mode)
        self.continuous = False
        self.bows = {}
        self.finger = None        # (x, y) of the fingering tip, if on the board
        self.loudness = 0.0

    def _strip(self, i):
        h = (BOARD_Y1 - BOARD_Y0) / len(STRINGS)
        return BOARD_Y0 + i * h, BOARD_Y0 + (i + 1) * h

    @property
    def midi(self):
        return STRINGS[self.string] + self.position

    # ---------------------------------------------------------------- input
    def update(self, hands, t):
        self.finger = None
        bow_speed = 0.0
        present = set()
        for hand in hands:
            x, y = float(hand.pts[INDEX_TIP, 0]), float(hand.pts[INDEX_TIP, 1])
            if BOARD_X0 - 0.01 <= x <= BOARD_X1 + 0.01 and BOARD_Y0 - 0.02 <= y <= BOARD_Y1 + 0.02:
                self.finger = (x, y)
                self.string = int(np.clip((y - BOARD_Y0) / (BOARD_Y1 - BOARD_Y0) * len(STRINGS), 0, len(STRINGS) - 1))
                pos = (x - BOARD_X0) / (BOARD_X1 - BOARD_X0) * POSITIONS - 0.5
                pos = float(np.clip(pos, 0, POSITIONS - 1))
                self.position = pos if self.continuous else float(round(pos))
                continue

            present.add(hand.label)
            b = self.bows.setdefault(hand.label, BowHand(trail=[]))
            dt = t - b.t
            if b.t < 0 or dt > 0.25 or dt <= 0:
                b.speed = 0.0
            else:
                raw = abs(x - b.x) / dt
                b.speed = self.SMOOTH * raw + (1 - self.SMOOTH) * b.speed
            b.x, b.y, b.t = x, y, t
            b.trail = (b.trail + [(x, y)])[-12:]
            if BOW_X0 - 0.02 <= x <= BOW_X1 + 0.02 and BOW_Y0 - 0.04 <= y <= BOW_Y1 + 0.04:
                bow_speed = max(bow_speed, b.speed)

        for label in list(self.bows):
            if label not in present:
                del self.bows[label]

        self.loudness = float(np.clip((bow_speed - self.BOW_MIN) / (self.BOW_FULL - self.BOW_MIN), 0, 1))
        self.voice.set(freq=midi_to_hz(self.midi), amp=self.loudness ** 0.7)

    def on_key(self, key):
        if key == ord("c"):
            self.continuous = not self.continuous
            if not self.continuous:
                self.position = float(round(self.position))
            return True
        return False

    def on_click(self, x, y):
        if BOARD_X0 <= x <= BOARD_X1 and BOARD_Y0 <= y <= BOARD_Y1:
            self.string = int((y - BOARD_Y0) / (BOARD_Y1 - BOARD_Y0) * len(STRINGS))
            self.position = float(round(np.clip((x - BOARD_X0) / (BOARD_X1 - BOARD_X0) * POSITIONS - 0.5, 0, POSITIONS - 1)))

    def deactivate(self):
        self.voice.set(amp=0.0)
        self.bows.clear()

    def status(self):
        cents = (self.midi - round(self.midi)) * 100
        mode = "continuous" if self.continuous else "snapped"
        return f"{note_name(int(round(self.midi)))}{cents:+.0f}c  {mode}  bow {self.loudness:.0%}"

    # -------------------------------------------------------------- drawing
    def draw(self, frame, t):
        h, w = frame.shape[:2]
        accent = (40, 150, 255)

        def P(x, y):
            return int(x * w), int(y * h)

        overlay = frame.copy()
        cv2.rectangle(overlay, P(BOARD_X0, BOARD_Y0), P(BOARD_X1, BOARD_Y1), (20, 20, 20), -1)
        cv2.rectangle(overlay, P(BOW_X0, BOW_Y0), P(BOW_X1, BOW_Y1), (30, 55, 95), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        # fingerboard: one strip per string, a cell per note
        cell = (BOARD_X1 - BOARD_X0) / POSITIONS
        for i, open_midi in enumerate(STRINGS):
            sy0, sy1 = self._strip(i)
            cy = int((sy0 + sy1) / 2 * h)
            for p in range(POSITIONS):
                midi = open_midi + p
                x0 = BOARD_X0 + p * cell
                active = i == self.string and int(round(self.position)) == p
                if active:
                    cv2.rectangle(frame, P(x0 + 0.002, sy0 + 0.006), P(x0 + cell - 0.002, sy1 - 0.006), accent, -1)
                if midi % 12 in NATURAL or active:
                    color = (255, 255, 255) if active else (200, 200, 200)
                    centered_text(frame, note_name(midi)[:-1], (int((x0 + cell / 2) * w), cy - 9), 0.38, color)
            thick = 3 if i == self.string else 1
            sc = (255, 255, 255) if i == self.string else (150, 150, 150)
            cv2.line(frame, P(BOARD_X0, (sy0 + sy1) / 2 + 0.012), P(BOARD_X1, (sy0 + sy1) / 2 + 0.012), sc, thick, cv2.LINE_AA)
            cv2.putText(frame, note_name(open_midi), P(BOARD_X0 + 0.003, sy1 - 0.008), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1, cv2.LINE_AA)
        if self.continuous:  # exact pitch marker
            mx = BOARD_X0 + (self.position + 0.5) * cell
            sy0, sy1 = self._strip(self.string)
            cv2.line(frame, P(mx, sy0), P(mx, sy1), (80, 255, 120), 2, cv2.LINE_AA)

        # bowing area: the four strings run vertically under the bow
        for i in range(len(STRINGS)):
            sx = BOW_X0 + (BOW_X1 - BOW_X0) * (0.35 + 0.1 * i)
            wob = self.loudness * 5 * math.sin(2 * math.pi * 19 * t + i) if i == self.string else 0
            cv2.line(frame, (int(sx * w + wob), int(BOW_Y0 * h)), (int(sx * w - wob), int(BOW_Y1 * h)),
                     (230, 230, 230) if i == self.string else (130, 130, 130), 2 if i == self.string else 1, cv2.LINE_AA)
        cv2.rectangle(frame, P(BOW_X0, BOW_Y0), P(BOW_X1, BOW_Y1), (90, 140, 200), 2, cv2.LINE_AA)
        centered_text(frame, "BOW  <->", P((BOW_X0 + BOW_X1) / 2, BOW_Y1 - 0.03), 0.5, (220, 220, 220))
        # loudness meter along the top of the bowing area
        cv2.rectangle(frame, P(BOW_X0, BOW_Y0 - 0.025), P(BOW_X0 + (BOW_X1 - BOW_X0) * self.loudness, BOW_Y0 - 0.01), accent, -1)

        label = note_name(int(round(self.midi)))
        centered_text(frame, label, P((BOARD_X0 + BOARD_X1) / 2, BOARD_Y0 - 0.05), 1.1, (255, 255, 255), 2)

        for b in self.bows.values():  # the bow: a long stick through the bowing hand
            if b.trail and len(b.trail) > 1:
                pts = np.array([P(x, y) for x, y in b.trail], np.int32)
                cv2.polylines(frame, [pts], False, (60, 200, 255), 2, cv2.LINE_AA)
            cv2.line(frame, P(b.x - 0.16, b.y), P(b.x + 0.16, b.y), (40, 90, 150), 5, cv2.LINE_AA)
            cv2.line(frame, P(b.x - 0.16, b.y), P(b.x + 0.16, b.y), (220, 220, 200), 1, cv2.LINE_AA)
        if self.finger:
            cv2.circle(frame, P(*self.finger), 10, (255, 180, 60), -1, cv2.LINE_AA)
            cv2.circle(frame, P(*self.finger), 10, (30, 30, 30), 2, cv2.LINE_AA)
