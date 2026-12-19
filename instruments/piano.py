"""Air piano.

A two-octave keyboard along the bottom of the screen, played with the index,
middle, ring and little fingers of both hands. A finger presses a key by tapping
down *relative to its own knuckle*, so moving the whole hand around to reach
other keys never plays anything - only the finger motion does. The key is the one
under the fingertip; the note holds while the finger stays down and is damped
when it lifts (or keeps ringing with the sustain pedal on).
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from guitar_synth import note_name
from hand_tracker import MIDDLE_MCP, WRIST
from instruments.base import Instrument
from instruments.ui import centered_text
from piano_synth import PianoBank

FINGERS = [(8, 5), (12, 9), (16, 13), (20, 17)]  # (tip, knuckle) index..pinky
WHITE_PCS = [0, 2, 4, 5, 7, 9, 11]
HAS_SHARP = {0, 2, 5, 7, 9}  # C D F G A

KB_X0, KB_X1, KB_Y0, KB_Y1, BLACK_Y1 = 0.03, 0.97, 0.56, 0.86, 0.72
TOUCH_MARGIN = 0.10  # fingertips this far above the keys still count as "over the keyboard"


@dataclass
class Key:
    midi: int
    x0: float
    x1: float
    black: bool
    lit: float = 0.0
    held: int = 0  # number of fingers holding it down


@dataclass
class Finger:
    lo: float = 0.0     # highest finger position seen while up (the rest baseline)
    hi: float = 0.0     # lowest position seen while pressed
    off: float = 0.0
    down: bool = False
    key: Key = None
    x: float = 0.0
    y: float = 0.0


class Piano(Instrument):
    name = "Piano"
    help = "Hover over the keys, tap fingers down to play | p sustain pedal | - = octave | click keys"

    PRESS = 0.22       # finger drop (in palm lengths) relative to its rest position to press
    RELEASE = 0.12     # lift (palm lengths) from its lowest point to release
    RELAX = 1.5        # 1/s: slow posture changes are absorbed into the rest baseline

    def __init__(self, engine):
        self.engine = engine
        self.bank = PianoBank()
        self.base = 60          # C4 = leftmost key
        self.sustain = False
        self.fingers = {}       # (hand label, finger index) -> Finger
        self.last_seen = {}
        self.sustained = set()  # tags kept ringing by the pedal
        self._build_keys()
        self.bank.warm(range(self.base - 12, self.base + 37))
        self.notes = 0
        self._last_draw_t = None

    def _build_keys(self):
        whites = 14
        ww = (KB_X1 - KB_X0) / whites
        self.keys = []
        for i in range(whites):
            octave, step = divmod(i, 7)
            midi = self.base + 12 * octave + WHITE_PCS[step]
            self.keys.append(Key(midi, KB_X0 + i * ww, KB_X0 + (i + 1) * ww, False))
            if WHITE_PCS[step] in HAS_SHARP and i < whites - 1:
                cx = KB_X0 + (i + 1) * ww
                self.keys.append(Key(midi + 1, cx - 0.3 * ww, cx + 0.3 * ww, True))

    def key_at(self, x, y):
        if y < KB_Y0 - TOUCH_MARGIN or y > KB_Y1 + 0.04:
            return None
        if y <= BLACK_Y1:
            for k in self.keys:
                if k.black and k.x0 <= x <= k.x1:
                    return k
        for k in self.keys:
            if not k.black and k.x0 <= x <= k.x1:
                return k
        return None

    # ---------------------------------------------------------------- input
    def update(self, hands, t):
        present = set()
        for hand in hands:
            present.add(hand.label)
            pts = hand.pts
            palm = float(np.linalg.norm(pts[MIDDLE_MCP, :2] - pts[WRIST, :2])) + 1e-6
            dt = t - self.last_seen.get(hand.label, -1.0)
            fresh = dt > 0.2 or dt <= 0
            self.last_seen[hand.label] = t
            for fi, (tip, mcp) in enumerate(FINGERS):
                f = self.fingers.setdefault((hand.label, fi), Finger())
                f.x, f.y = float(pts[tip, 0]), float(pts[tip, 1])
                off = float(pts[tip, 1] - pts[mcp, 1]) / palm  # grows as the finger taps down
                if fresh:
                    self._lift(f)
                    f.lo = f.off = off
                    continue
                speed = (off - f.off) / dt
                f.off = off
                if not f.down:
                    f.lo = min(off, f.lo + (off - f.lo) * min(1.0, dt * self.RELAX))
                    if off - f.lo > self.PRESS:
                        f.down, f.hi = True, off
                        key = self.key_at(f.x, f.y)
                        if key:
                            self._press(f, key, speed)
                else:
                    f.hi = max(f.hi, off)
                    if f.hi - off > self.RELEASE:
                        self._lift(f)
                        f.lo = off

        for (label, fi), f in self.fingers.items():
            if label not in present and f.down:
                self._lift(f)

    def _press(self, finger, key, speed):
        gain = 0.45 + 0.55 * float(np.clip(speed / 4.0, 0.0, 1.0))
        tag = f"pno{key.midi}"
        self.sustained.discard(tag)
        self.engine.play(self.bank.get(key.midi), gain=gain, pan=(key.x0 - 0.5) * 0.8, tag=tag, choke=(tag,))
        finger.key = key
        key.held += 1
        key.lit = 1.0
        self.notes += 1

    def _lift(self, finger):
        finger.down = False
        key, finger.key = finger.key, None
        if key is None:
            return
        key.held = max(0, key.held - 1)
        if key.held == 0:
            tag = f"pno{key.midi}"
            if self.sustain:
                self.sustained.add(tag)
            else:
                self.engine.release({tag}, fade=0.18)

    def _set_sustain(self, on):
        self.sustain = on
        if not on and self.sustained:
            self.engine.release(self.sustained, fade=0.3)
            self.sustained = set()

    def _shift(self, octaves):
        new = int(np.clip(self.base + 12 * octaves, 36, 72))
        if new != self.base:
            for f in self.fingers.values():
                self._lift(f)
            self.base = new
            self._build_keys()
            self.bank.warm(range(self.base, self.base + 25))

    def on_key(self, key):
        if key == ord("p"):
            self._set_sustain(not self.sustain)
            return True
        if key == ord("-"):
            self._shift(-1)
            return True
        if key == ord("="):
            self._shift(1)
            return True
        return False

    def on_click(self, x, y):
        k = self.key_at(x, y)
        if k:
            self.engine.play(self.bank.get(k.midi), gain=0.8, pan=(k.x0 - 0.5) * 0.8,
                             tag=f"pno{k.midi}", choke=(f"pno{k.midi}",))
            k.lit = 1.0

    def deactivate(self):
        for f in self.fingers.values():
            self._lift(f)

    def status(self):
        return f"{note_name(self.base)}-{note_name(self.base + 23)}  sustain {'on' if self.sustain else 'off'}   notes {self.notes}"

    # -------------------------------------------------------------- drawing
    def draw(self, frame, t):
        h, w = frame.shape[:2]
        dt = 0.0 if self._last_draw_t is None else t - self._last_draw_t
        self._last_draw_t = t
        accent = (40, 150, 255)

        def X(x):
            return int(x * w)

        y0, y1, yb = int(KB_Y0 * h), int(KB_Y1 * h), int(BLACK_Y1 * h)
        overlay = frame.copy()
        for k in self.keys:
            if not k.black:
                pressed = k.held or k.lit > 0.05
                col = tuple(int(255 + (a - 255) * max(k.lit, 0.8 if k.held else 0)) for a in accent) if pressed else (245, 245, 245)
                cv2.rectangle(overlay, (X(k.x0), y0), (X(k.x1), y1), col, -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        for k in self.keys:
            if not k.black:
                cv2.rectangle(frame, (X(k.x0), y0), (X(k.x1), y1), (40, 40, 40), 1)
                if k.midi % 12 == 0:
                    centered_text(frame, note_name(k.midi), ((X(k.x0) + X(k.x1)) // 2, y1 - 14), 0.45, (60, 60, 60) if not k.held else (255, 255, 255))
        for k in self.keys:
            if k.black:
                col = accent if (k.held or k.lit > 0.3) else (25, 25, 25)
                cv2.rectangle(frame, (X(k.x0), y0), (X(k.x1), yb), col, -1)
                cv2.rectangle(frame, (X(k.x0), y0), (X(k.x1), yb), (0, 0, 0), 1)
        for k in self.keys:
            k.lit *= math.exp(-dt * 5)

        if self.sustain:
            centered_text(frame, "SUSTAIN", (w // 2, y0 - 24), 0.6, accent, 2)

        for (label, fi), f in self.fingers.items():
            if t - self.last_seen.get(label, -1) > 0.3:
                continue
            p = (X(f.x), int(f.y * h))
            if f.down:
                cv2.circle(frame, p, 9, accent, -1, cv2.LINE_AA)
                cv2.circle(frame, p, 9, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                # ring shrinks as the finger approaches the press threshold
                progress = float(np.clip((f.off - f.lo) / self.PRESS, 0, 1))
                cv2.circle(frame, p, int(12 - 6 * progress), (255, 255, 255), 2, cv2.LINE_AA)
