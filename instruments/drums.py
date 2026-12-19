"""Air drums.

Each index fingertip is a drumstick tip. A pad plays in two ways:
  * hover   - the tip slides/moves into a pad (from outside it or from a neighbour)
  * strike  - the tip moves down fast and then suddenly decelerates while over a
              pad (the moment a real stick would meet the head), so you can keep
              tapping the same pad without leaving it.
Speed sets the loudness. The pads sit in two compact 2x2 clusters, one per hand,
in the bottom corners so neighbouring pads are a short move apart. Hitting the hi-hat with an open palm plays
the open hi-hat; a fist / pointing finger plays it closed.
"""
import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from drum_synth import build_kit
from hand_tracker import INDEX_MCP, INDEX_TIP, extended_fingers
from instruments.base import Instrument
from instruments.ui import centered_text

STICK_COLORS = {"Left": (255, 180, 60), "Right": (60, 200, 255)}


@dataclass
class Pad:
    name: str
    label: str
    cx: float
    cy: float
    rx: float
    ry: float
    color: tuple  # BGR
    pan: float
    key: str
    cymbal: bool = False
    flash: float = 0.0

    def dist(self, x, y):
        """Elliptical distance from centre: < 1 means inside the pad."""
        return ((x - self.cx) / self.rx) ** 2 + ((y - self.cy) / self.ry) ** 2


# Two 2x2 clusters. Rows stop short of the frame bottom so the palm (which sits
# below the fingertip) stays in view - MediaPipe loses the hand once it leaves.
ROW_TOP, ROW_BOTTOM = 0.50, 0.74
OUTER_L, INNER_L, INNER_R, OUTER_R = 0.12, 0.30, 0.70, 0.88
PAD_RX, PAD_RY = 0.075, 0.105


def default_pads():
    gold, wood, red, blue = (60, 190, 230), (60, 110, 200), (70, 70, 220), (200, 120, 60)
    rx, ry = PAD_RX, PAD_RY
    return [
        # left hand: cymbals on top, snare on the inside
        Pad("crash", "CRASH", OUTER_L, ROW_TOP, rx, ry, gold, -0.7, "e", cymbal=True),
        Pad("hihat", "HI-HAT", INNER_L, ROW_TOP, rx, ry, gold, -0.4, "a", cymbal=True),
        Pad("tom1", "TOM 1", OUTER_L, ROW_BOTTOM, rx, ry, blue, -0.6, "d"),
        Pad("snare", "SNARE", INNER_L, ROW_BOTTOM, rx, ry, red, -0.2, "s"),
        # right hand: mirror image, kick on the inside
        Pad("tom2", "TOM 2", INNER_R, ROW_TOP, rx, ry, blue, 0.4, "f"),
        Pad("ride", "RIDE", OUTER_R, ROW_TOP, rx, ry, gold, 0.7, "r", cymbal=True),
        Pad("kick", "KICK", INNER_R, ROW_BOTTOM, rx, ry, wood, 0.0, " "),
        Pad("floor", "FLOOR", OUTER_R, ROW_BOTTOM, rx, ry, blue, 0.6, "g"),
    ]


@dataclass
class Stick:
    x: float = 0.0
    y: float = 0.0
    t: float = -1.0
    vy: float = 0.0        # smoothed downward speed, frame-heights per second
    speed: float = 0.0     # smoothed speed in any direction, frame-heights per second
    pad: Pad = None        # pad the tip is hovering in
    armed: bool = False
    consumed: bool = False  # current down-stroke already played via hover
    peak: float = 0.0
    last_hit: float = -1.0
    last_pad: Pad = None
    open_palm: bool = False
    trail: deque = field(default_factory=lambda: deque(maxlen=10))


class DrumKit(Instrument):
    name = "Drums"
    help = "Hover into a pad or strike down | open palm on hi-hat = open hat | v hover on/off | [ ] sensitivity | keys e r a d f s g space"

    COOLDOWN = 0.08         # seconds before the same hand can replay the same pad
    RELEASE = 0.45          # fire when speed drops below this fraction of the stroke's peak
    SMOOTH = 0.65           # weight of the newest velocity sample
    ENTER, EXIT = 1.0, 1.3  # hover hysteresis (elliptical distance) so edge jitter doesn't retrigger
    ASPECT = 16 / 9         # converts horizontal speed to frame-heights

    def __init__(self, engine):
        self.engine = engine
        self.sounds = build_kit()
        self.pads = default_pads()
        self.sticks = {}
        self.arm_speed = 1.3    # downward speed (frame heights / s) that counts as a stroke
        self.hover = True
        self.ripples = []       # [x, y, t0, color]
        self.hits = 0
        self._last_draw_t = None

    # ---------------------------------------------------------------- input
    def update(self, hands, t):
        present = set()
        for hand in hands:
            present.add(hand.label)
            st = self.sticks.setdefault(hand.label, Stick())
            x, y = float(hand.pts[INDEX_TIP, 0]), float(hand.pts[INDEX_TIP, 1])
            st.open_palm = _is_open_palm(hand.pts)

            dt = t - st.t
            pad = self._hover_pad(x, y, st.pad)
            # first sighting, tracking gap, or a label swap teleporting the tip: restart this
            # stick, and don't play the pad the hand happens to appear in
            if st.t < 0 or dt > 0.2 or dt <= 0 or abs(x - st.x) > 0.25:
                st.vy, st.speed, st.armed, st.peak, st.consumed = 0.0, 0.0, False, 0.0, False
            else:
                vx_raw = (x - st.x) / dt * self.ASPECT
                vy_raw = (y - st.y) / dt
                st.vy = self.SMOOTH * vy_raw + (1 - self.SMOOTH) * st.vy
                st.speed = self.SMOOTH * math.hypot(vx_raw, vy_raw) + (1 - self.SMOOTH) * st.speed

                if self.hover and pad is not None and pad is not st.pad:
                    self._hover_hit(pad, st, x, y, t)
                    # a down-stroke that carried the tip into the pad must not play again
                    # when it decelerates a frame later
                    st.armed, st.peak, st.consumed = False, 0.0, st.vy > self.arm_speed * 0.5
                elif st.consumed:
                    st.consumed = st.vy > self.arm_speed * 0.5
                elif st.vy > self.arm_speed:
                    st.armed = True
                    st.peak = max(st.peak, st.vy)
                elif st.armed and st.vy < st.peak * self.RELEASE:
                    self._strike(x, y, st.peak, st, t)
                    st.armed, st.peak = False, 0.0
            st.pad = pad

            st.x, st.y, st.t = x, y, t
            st.trail.append((x, y))

        for label in list(self.sticks):
            if label not in present and t - self.sticks[label].t > 0.5:
                del self.sticks[label]

    def _ready(self, stick, pad, t):
        """Debounce per pad, so sweeping across neighbouring pads plays every one."""
        if pad is None or (pad is stick.last_pad and t - stick.last_hit < self.COOLDOWN):
            return False
        stick.last_hit, stick.last_pad = t, pad
        return True

    def _strike(self, x, y, peak, stick, t):
        pad = self._pad_at(x, y)
        if not self._ready(stick, pad, t):
            return
        loudness = np.clip((peak - self.arm_speed) / (1.5 * self.arm_speed), 0.0, 1.0)
        self._trigger(pad, 0.45 + 0.55 * loudness, open_hat=stick.open_palm, at=(x, y), t=t)

    def _hover_hit(self, pad, stick, x, y, t):
        if not self._ready(stick, pad, t):
            return
        loudness = np.clip(stick.speed / (3 * self.arm_speed), 0.0, 1.0)
        self._trigger(pad, 0.45 + 0.55 * loudness, open_hat=stick.open_palm, at=(x, y), t=t)

    def _hover_pad(self, x, y, current):
        best = min(self.pads, key=lambda p: p.dist(x, y))
        if best.dist(x, y) < self.ENTER:
            return best
        if current is not None and current.dist(x, y) < self.EXIT:
            return current
        return None

    def _pad_at(self, x, y):
        # a little forgiveness outside the drawn edge, pick the closest centre
        best = min(self.pads, key=lambda p: p.dist(x, y))
        return best if best.dist(x, y) < 1.6 else None

    def _trigger(self, pad, gain, open_hat=False, at=None, t=0.0):
        sound = pad.name
        tag, choke = pad.name, ()
        if pad.name == "hihat":
            sound = "hihat_open" if open_hat else "hihat"
            choke = ("hihat",)  # any hi-hat hit cuts a ringing open hat
        self.engine.play(self.sounds[sound], gain=gain, pan=pad.pan, tag=tag, choke=choke)
        pad.flash = 1.0
        x, y = at if at else (pad.cx, pad.cy)
        self.ripples.append([x, y, t, pad.color])
        self.hits += 1

    def on_key(self, key):
        if key == ord("["):
            self.arm_speed = min(4.0, self.arm_speed * 1.15)
            return True
        if key == ord("v"):
            self.hover = not self.hover
            return True
        if key == ord("]"):
            self.arm_speed = max(0.4, self.arm_speed / 1.15)
            return True
        for pad in self.pads:
            if key == ord(pad.key):
                self._trigger(pad, 0.9, t=self._last_draw_t or 0.0)
                return True
        return False

    def on_click(self, x, y):
        pad = self._pad_at(x, y)
        if pad:
            self._trigger(pad, 0.9, at=(x, y), t=self._last_draw_t or 0.0)

    def status(self):
        # higher number = needs less force
        return f"hover {'on' if self.hover else 'off'}   sensitivity {1.3 / self.arm_speed:.2f}x   hits {self.hits}"

    # -------------------------------------------------------------- drawing
    def draw(self, frame, t):
        h, w = frame.shape[:2]
        dt = 0.0 if self._last_draw_t is None else t - self._last_draw_t
        self._last_draw_t = t

        overlay = frame.copy()
        for pad in self.pads:
            pad.flash *= math.exp(-dt * 7)
            c = tuple(int(v + (255 - v) * pad.flash) for v in pad.color)
            center, axes = (int(pad.cx * w), int(pad.cy * h)), (int(pad.rx * w), int(pad.ry * h))
            cv2.ellipse(overlay, center, axes, 0, 0, 360, c, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.38, frame, 0.62, 0, frame)

        hovered = {id(st.pad) for st in self.sticks.values() if st.pad is not None}
        for pad in self.pads:
            center, axes = (int(pad.cx * w), int(pad.cy * h)), (int(pad.rx * w), int(pad.ry * h))
            rim = (255, 255, 255) if pad.flash > 0.3 else tuple(min(255, v + 60) for v in pad.color)
            thick = 2 + int(4 * pad.flash) + (2 if id(pad) in hovered else 0)
            cv2.ellipse(frame, center, axes, 0, 0, 360, rim, thick, cv2.LINE_AA)
            if pad.cymbal:
                for k in (0.65, 0.3):
                    cv2.ellipse(frame, center, (int(axes[0] * k), int(axes[1] * k)), 0, 0, 360, rim, 1, cv2.LINE_AA)
            centered_text(frame, pad.label, center, 0.55, (255, 255, 255))
            key = "SPACE" if pad.key == " " else pad.key.upper()
            centered_text(frame, key, (center[0], center[1] + 20), 0.4, (220, 220, 220))

        # expanding hit ripples
        alive = []
        for x, y, t0, color in self.ripples:
            age = t - t0
            if 0 <= age < 0.35:
                r = int(20 + age * 400)
                cv2.circle(frame, (int(x * w), int(y * h)), r, color, max(1, int(6 * (1 - age / 0.35))), cv2.LINE_AA)
                alive.append([x, y, t0, color])
            elif age < 0:
                alive.append([x, y, t0, color])
        self.ripples = alive

        for label, st in self.sticks.items():
            self._draw_stick(frame, label, st, t)
        self._draw_meters(frame)

    def _draw_stick(self, frame, label, st, t):
        h, w = frame.shape[:2]
        color = STICK_COLORS.get(label, (200, 200, 200))
        pts = [(int(x * w), int(y * h)) for x, y in st.trail]
        for i in range(1, len(pts)):
            cv2.line(frame, pts[i - 1], pts[i], color, max(1, i // 2), cv2.LINE_AA)
        tip = (int(st.x * w), int(st.y * h))
        hot = st.armed or (t - st.last_hit) < 0.1
        cv2.circle(frame, tip, 14 if hot else 10, (255, 255, 255) if hot else color, -1, cv2.LINE_AA)
        cv2.circle(frame, tip, 14 if hot else 10, (30, 30, 30), 2, cv2.LINE_AA)
        if st.open_palm:
            cv2.putText(frame, "open", (tip[0] + 16, tip[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    def _draw_meters(self, frame):
        """Downward-speed bars (bottom centre, between the clusters) showing what counts as a stroke."""
        h, w = frame.shape[:2]
        x0, bottom, height, full = w // 2 - 24, h - 60, 120, self.arm_speed * 3
        for i, label in enumerate(("Left", "Right")):
            x = x0 + i * 30
            cv2.rectangle(frame, (x, bottom - height), (x + 18, bottom), (60, 60, 60), 1)
            st = self.sticks.get(label)
            if st:
                frac = float(np.clip(st.vy / full, 0, 1))
                cv2.rectangle(frame, (x + 1, bottom - int(height * frac)), (x + 17, bottom - 1),
                              (255, 255, 255) if st.armed else STICK_COLORS[label], -1)
            cv2.putText(frame, label[0], (x + 4, bottom + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        thr_y = bottom - int(height / 3)
        cv2.line(frame, (x0 - 4, thr_y), (x0 + 52, thr_y), (80, 80, 255), 1)


def _is_open_palm(pts):
    # spread hand also has the index tip well clear of its knuckle
    return extended_fingers(pts) >= 4 and np.linalg.norm(pts[INDEX_TIP, :2] - pts[INDEX_MCP, :2]) > 0.05
