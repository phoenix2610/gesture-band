"""Global gestures that work in every mode.

Mode switching: a finger snap. A snap is too fast for a webcam to see in motion,
so it is detected as two poses in sequence instead, both of which are held long
enough for even a low-frame-rate camera to catch:
  1. READY   - thumb tip pressed against the middle fingertip, middle finger reaching
               out (not curled into a fist), and the hand HELD STILL for a moment.
               Playing hands are moving, so a relaxed thumb brushing the middle finger
               mid-performance never arms a snap. A green ring shows when it's armed.
  2. SNAPPED - middle finger slapped down into the palm, thumb now apart from it
An armed READY followed by SNAPPED within WINDOW seconds is a snap.

All distances are divided by the palm length (wrist -> middle knuckle), so they
don't depend on how far the hand is from the camera.
"""
from dataclasses import dataclass

import cv2
import numpy as np

WRIST, THUMB_TIP, MIDDLE_MCP, MIDDLE_TIP = 0, 4, 9, 12
PALM = [0, 5, 9, 13, 17]


def snap_measures(pts):
    """(pinch, reach): thumb-to-middle-tip gap and middle-tip-to-wrist distance, in palm lengths."""
    xy = pts[:, :2]
    palm = np.linalg.norm(xy[MIDDLE_MCP] - xy[WRIST]) + 1e-6
    pinch = np.linalg.norm(xy[THUMB_TIP] - xy[MIDDLE_TIP]) / palm
    reach = np.linalg.norm(xy[MIDDLE_TIP] - xy[WRIST]) / palm
    return pinch, reach


@dataclass
class _HandState:
    t: float = -1.0
    center: np.ndarray = None
    ready_since: float = None   # start of the current still READY hold
    armed_at: float = -1e9      # last time the hold was long enough


class SnapDetector:
    READY_PINCH = 0.35   # thumb and middle tip touching
    READY_REACH = 1.0    # ...with the middle finger out, not tucked in a fist
    READY_HOLD = 0.12    # seconds the READY pose must be held (2 frames even at 5 fps)
    STILL = 3.0          # max palm speed while READY, in palm lengths per second
    SNAP_REACH = 0.9     # middle tip pulled in towards the wrist / palm
    SNAP_APART = 0.6     # ...and no longer touching the thumb
    WINDOW = 0.6         # max seconds from the last armed READY frame to SNAPPED
    COOLDOWN = 0.8

    def __init__(self):
        self.states = {}
        self.blocked_until = 0.0
        self.armed_hands = []
        self.readings = []  # (hand, pinch, reach, speed) for the debug overlay

    def update(self, hands, t):
        """Returns the label ("Left"/"Right") of the hand that snapped, or None."""
        self.armed_hands, self.readings = [], []
        fired = None
        seen = set()
        for hand in hands:
            seen.add(hand.label)
            st = self.states.setdefault(hand.label, _HandState())
            xy = hand.pts[:, :2]
            palm = np.linalg.norm(xy[MIDDLE_MCP] - xy[WRIST]) + 1e-6
            center = xy[PALM].mean(axis=0)
            dt = t - st.t
            if st.center is not None and 0 < dt < 0.4:
                speed = float(np.linalg.norm(center - st.center) / dt / palm)
            else:
                speed = float("inf")  # no history yet: can't call it still
            st.t, st.center = t, center

            pinch, reach = snap_measures(hand.pts)
            self.readings.append((hand, pinch, reach, speed))
            ready = pinch < self.READY_PINCH and reach > self.READY_REACH
            if ready and speed < self.STILL:
                if st.ready_since is None:
                    st.ready_since = t
                if t - st.ready_since >= self.READY_HOLD:
                    st.armed_at = t
                    self.armed_hands.append(hand)
            else:
                st.ready_since = None
                snapped = pinch > self.SNAP_APART and reach < self.SNAP_REACH
                if snapped and t - st.armed_at < self.WINDOW and t >= self.blocked_until and fired is None:
                    fired = hand.label
                    self.blocked_until = t + self.COOLDOWN
                    for s in self.states.values():
                        s.armed_at, s.ready_since = -1e9, None

        for label in list(self.states):
            if label not in seen:
                del self.states[label]
        return fired

    def draw(self, frame, debug=False):
        h, w = frame.shape[:2]
        for hand in self.armed_hands:  # armed indicator: a snap now will switch instrument
            p = hand.px(THUMB_TIP, w, h)
            cv2.circle(frame, p, 16, (80, 255, 120), 2, cv2.LINE_AA)
        if debug:
            for hand, pinch, reach, speed in self.readings:
                x, y = hand.px(WRIST, w, h)
                cv2.putText(frame, f"pinch {pinch:.2f} reach {reach:.2f} move {min(speed, 99):.1f}", (x - 110, y + 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 255, 120), 1, cv2.LINE_AA)
