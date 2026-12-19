"""Air guitar.

Bottom-left: chord buttons. Hover a fingertip over one to select it - it stays
selected (latched) until you pick another, so the chord hand can rest.
Bottom-right: six strings. Move a fingertip through them: every string you cross
is plucked at the moment you cross it, so a fast swipe is a strum, a slow one an
arpeggio, and an upward swipe plays them high-to-low like a real up-strum.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from guitar_synth import OPEN_STRINGS, StringBank, note_name
from hand_tracker import INDEX_TIP
from instruments.base import Instrument
from instruments.ui import Button, button_at, centered_text


@dataclass
class Chord:
    name: str
    frets: list  # low E -> high E, None = string not played
    key: str


CHORDS = [  # top row then bottom row
    Chord("Em", [0, 2, 2, 0, 0, 0], "a"),
    Chord("G", [3, 2, 0, 0, 0, 3], "s"),
    Chord("C", [None, 3, 2, 0, 1, 0], "d"),
    Chord("D", [None, None, 0, 2, 3, 2], "f"),
    Chord("Am", [None, 0, 2, 2, 1, 0], "g"),
    Chord("E", [0, 2, 2, 1, 0, 0], "j"),
    Chord("A", [None, 0, 2, 2, 2, 0], "k"),
    Chord("F", [1, 3, 3, 2, 1, 1], "l"),
]

# layout (normalised). Same bottom limit as the drums so the palm stays in frame.
GRID_X0, GRID_Y0, BTN_W, BTN_H, GAP_X, GAP_Y, COLS = 0.03, 0.50, 0.09, 0.16, 0.013, 0.02, 4
ZONE_X0, ZONE_X1, ZONE_Y0, ZONE_Y1 = 0.57, 0.97, 0.47, 0.87
STRING_Y = list(np.linspace(0.52, 0.82, 6))  # low E at the top, like looking down at a guitar

PICK_COLORS = {"Left": (255, 180, 60), "Right": (60, 200, 255)}


@dataclass
class Pick:
    x: float = 0.0
    y: float = 0.0
    t: float = -1.0
    sides: list = None    # per string: -1 tip above it, +1 below it
    button: Button = None  # chord button being hovered


class AirGuitar(Instrument):
    name = "Air Guitar"
    help = "Hover a chord (left) | swipe through the strings (right) | o overdrive  m palm mute | keys a s d f g j k l, space strum"

    DEAD = 0.008          # deadband around each string so a resting tip can't buzz it
    MIN_SPACING = 0.004   # seconds between strings in a strum, even if they're crossed in one frame
    HOVER_MARGIN = 0.015  # chord-button hysteresis

    def __init__(self, engine):
        self.engine = engine
        self.bank = StringBank()
        self.bank.warm({OPEN_STRINGS[i] + f for c in CHORDS for i, f in enumerate(c.frets) if f is not None})
        self.buttons = []
        for i, chord in enumerate(CHORDS):
            r, c = divmod(i, COLS)
            x0 = GRID_X0 + c * (BTN_W + GAP_X)
            y0 = GRID_Y0 + r * (BTN_H + GAP_Y)
            self.buttons.append(Button(x0, y0, x0 + BTN_W, y0 + BTN_H, chord))
        self.chord = CHORDS[1]  # G
        self.picks = {}
        self.drive = False
        self.muted = False
        self.vib = [0.0] * 6
        self.chord_flash = 0.0
        self.strums = 0
        self._last_draw_t = None

    # ---------------------------------------------------------------- input
    def update(self, hands, t):
        present = set()
        for hand in hands:
            present.add(hand.label)
            st = self.picks.setdefault(hand.label, Pick())
            x, y = float(hand.pts[INDEX_TIP, 0]), float(hand.pts[INDEX_TIP, 1])
            dt = t - st.t
            fresh = st.t < 0 or dt > 0.2 or dt <= 0 or abs(x - st.x) > 0.25

            button = button_at(self.buttons, x, y, st.button, self.HOVER_MARGIN)
            if button is not None and button is not st.button:
                self._select(button.payload)
            st.button = button

            sides = self._sides(y, None if fresh else st.sides)
            in_zone = ZONE_X0 - 0.02 <= x <= ZONE_X1 + 0.02 and ZONE_X0 - 0.02 <= st.x <= ZONE_X1 + 0.02
            if not fresh and in_zone and st.sides is not None and y != st.y:
                crossed = []
                for i, (old, new) in enumerate(zip(st.sides, sides)):
                    if old != new:
                        frac = float(np.clip((STRING_Y[i] - st.y) / (y - st.y), 0.0, 1.0))
                        crossed.append((frac, i))
                if crossed:
                    self._pluck(crossed, dt, speed=abs(y - st.y) / dt)
            st.sides = sides
            st.x, st.y, st.t = x, y, t

        for label in list(self.picks):
            if label not in present and t - self.picks[label].t > 0.5:
                del self.picks[label]

    def _sides(self, y, prev):
        sides = []
        for i, sy in enumerate(STRING_Y):
            d = y - sy
            if d > self.DEAD:
                sides.append(1)
            elif d < -self.DEAD:
                sides.append(-1)
            else:
                sides.append(prev[i] if prev else (1 if d >= 0 else -1))
        return sides

    def _select(self, chord):
        if chord is not self.chord:
            self.chord = chord
            self.chord_flash = 1.0

    def _pluck(self, crossed, dt, speed):
        """crossed: [(fraction of this frame at which the string was crossed, string index)]"""
        gain = 0.4 + 0.6 * float(np.clip(speed / 3.0, 0.0, 1.0))
        crossed.sort()
        first, last_delay = crossed[0][0], -1.0
        for frac, i in crossed:
            delay = max((frac - first) * dt, last_delay + self.MIN_SPACING)
            last_delay = delay
            fret = self.chord.frets[i]
            if fret is None:
                continue
            buf = self.bank.get(OPEN_STRINGS[i] + fret, self.muted, self.drive)
            tag = f"gtr{i}"
            # re-plucking a string stops its previous ring, like a real string
            self.engine.play(buf, gain=gain, pan=-0.25 + 0.1 * i, tag=tag, choke=(tag,), delay=delay)
            self.vib[i] = max(self.vib[i], gain)
        self.strums += 1

    def _keyboard_strum(self, down=True):
        order = range(6) if down else range(5, -1, -1)
        self._pluck([(n / 5, i) for n, i in enumerate(order)], dt=0.06, speed=2.4)

    def on_key(self, key):
        if key == ord(" "):
            self._keyboard_strum(down=True)
            return True
        if key == ord("o"):
            self.drive = not self.drive
            return True
        if key == ord("m"):
            self.muted = not self.muted
            return True
        for chord in CHORDS:
            if key == ord(chord.key):
                self._select(chord)
                return True
        return False

    def on_click(self, x, y):
        button = button_at(self.buttons, x, y)
        if button:
            self._select(button.payload)
        elif ZONE_X0 <= x <= ZONE_X1 and ZONE_Y0 <= y <= ZONE_Y1:
            self._keyboard_strum(down=True)

    def status(self):
        tone = "overdrive" if self.drive else "clean"
        return f"{self.chord.name}  {tone}{'  palm-mute' if self.muted else ''}   strums {self.strums}"

    # -------------------------------------------------------------- drawing
    def draw(self, frame, t):
        h, w = frame.shape[:2]
        dt = 0.0 if self._last_draw_t is None else t - self._last_draw_t
        self._last_draw_t = t
        decay = math.exp(-dt * 4)
        self.vib = [v * decay for v in self.vib]
        self.chord_flash *= math.exp(-dt * 6)

        def P(x, y):
            return int(x * w), int(y * h)

        hovered = {id(st.button) for st in self.picks.values() if st.button is not None}
        accent = (40, 150, 255)

        overlay = frame.copy()
        for b in self.buttons:
            fill = accent if b.payload is self.chord else (60, 50, 40)
            cv2.rectangle(overlay, P(b.x0, b.y0), P(b.x1, b.y1), fill, -1)
        cv2.rectangle(overlay, P(ZONE_X0, ZONE_Y0), P(ZONE_X1, ZONE_Y1), (30, 55, 95), -1)
        cv2.circle(overlay, P((ZONE_X0 + ZONE_X1) / 2, (ZONE_Y0 + ZONE_Y1) / 2), int(0.14 * h), (15, 25, 40), -1)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        # chord buttons
        for b in self.buttons:
            selected = b.payload is self.chord
            rim = (255, 255, 255) if selected or id(b) in hovered else (150, 150, 150)
            thick = 2 + (2 if id(b) in hovered else 0) + (int(3 * self.chord_flash) if selected else 0)
            cv2.rectangle(frame, P(b.x0, b.y0), P(b.x1, b.y1), rim, thick, cv2.LINE_AA)
            cx, cy = P((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2)
            centered_text(frame, b.payload.name, (cx, cy - 6), 0.9, (255, 255, 255), 2)
            centered_text(frame, b.payload.key.upper(), (cx, cy + 26), 0.4, (220, 220, 220))

        # big current-chord readout above the strings
        cv2.rectangle(frame, P(ZONE_X0, ZONE_Y0), P(ZONE_X1, ZONE_Y1), (90, 140, 200), 2, cv2.LINE_AA)
        label = self.chord.name + ("  DRIVE" if self.drive else "") + ("  MUTE" if self.muted else "")
        cx = int((ZONE_X0 + ZONE_X1) / 2 * w)
        centered_text(frame, label, (cx, int((ZONE_Y0 - 0.05) * h)), 1.1, (255, 255, 255), 2)

        # strings, wobbling while they ring
        x0, x1 = int(ZONE_X0 * w) + 10, int(ZONE_X1 * w) - 10
        xs = np.linspace(x0, x1, 40)
        u = np.linspace(0, 1, 40)
        for i, sy in enumerate(STRING_Y):
            fret = self.chord.frets[i]
            amp = self.vib[i] * 9 * math.sin(2 * math.pi * (17 + 3 * i) * t)
            ys = sy * h + amp * np.sin(math.pi * u)
            pts = np.stack([xs, ys], axis=1).astype(np.int32)
            if fret is None:
                color = (90, 90, 90)
            elif i < 3:
                color = (90, 170, 215)  # wound bronze strings
            else:
                color = (225, 225, 225)
            color = tuple(int(c + (255 - c) * min(1.0, self.vib[i])) for c in color)
            cv2.polylines(frame, [pts], False, color, max(1, 4 - i * 2 // 3), cv2.LINE_AA)
            name = "x" if fret is None else note_name(OPEN_STRINGS[i] + fret)
            cv2.putText(frame, name, (x0 - 52, int(sy * h) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (230, 230, 230) if fret is not None else (120, 120, 120), 1, cv2.LINE_AA)

        for label_, st in self.picks.items():
            tip = P(st.x, st.y)
            cv2.circle(frame, tip, 10, PICK_COLORS.get(label_, (200, 200, 200)), -1, cv2.LINE_AA)
            cv2.circle(frame, tip, 10, (30, 30, 30), 2, cv2.LINE_AA)
