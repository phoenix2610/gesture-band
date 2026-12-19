"""Webcam capture + MediaPipe hand landmarks."""
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# landmark indices
WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP, RING_TIP, PINKY_MCP, PINKY_TIP = 0, 4, 5, 8, 9, 12, 16, 17, 20

# (tip, pip) landmark pairs for index..pinky
FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


@dataclass
class Hand:
    label: str          # "Left" / "Right" (from the player's point of view)
    pts: np.ndarray     # (21, 3) normalised x, y in [0, 1], z relative depth
    score: float

    def px(self, idx, w, h):
        return int(self.pts[idx, 0] * w), int(self.pts[idx, 1] * h)


def _lock_framerate(index):
    """Many UVC webcams drop to ~5 fps in dim light to expose longer, which kills
    fast gesture tracking. Ask the driver to hold the frame rate instead."""
    if shutil.which("v4l2-ctl"):
        subprocess.run(["v4l2-ctl", "-d", f"/dev/video{index}", "-c", "exposure_dynamic_framerate=0"],
                       capture_output=True)


def extended_fingers(pts):
    """How many of index..pinky are straight (tip clearly farther from the wrist than
    its middle joint). Works palm-on and edge-on, since it only uses 2-D distances
    along each finger."""
    wrist = pts[WRIST, :2]
    return sum(
        np.linalg.norm(pts[tip, :2] - wrist) > np.linalg.norm(pts[pip, :2] - wrist) * 1.15
        for tip, pip in FINGERS
    )


class Camera:
    """Reads frames on a background thread so we always process the newest one."""

    def __init__(self, index=0, width=1280, height=720, fps=30):
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        _lock_framerate(index)
        self._cond = threading.Condition()
        self._frame, self._t, self._id, self._last_read = None, 0.0, 0, 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._cond:
                self._frame, self._t = frame, time.monotonic()
                self._id += 1
                self._cond.notify_all()

    def read(self, timeout=1.0):
        """Block until a frame newer than the last one returned is available."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._id != self._last_read, timeout):
                return None, 0.0
            self._last_read = self._id
            return self._frame, self._t

    def release(self):
        self._running = False
        self._thread.join(timeout=1)
        self.cap.release()


class HandTracker:
    def __init__(self, model_path, max_hands=2):
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, frame_bgr, t):
        """frame_bgr must already be mirrored (selfie view) so handedness labels match the player."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(t * 1000), self._last_ts + 1)
        self._last_ts = ts
        result = self.landmarker.detect_for_video(image, ts)

        hands, seen = [], set()
        for lms, handed in zip(result.hand_landmarks, result.handedness):
            label = handed[0].category_name
            if label in seen:  # both hands got the same label this frame
                label = "Left" if label == "Right" else "Right"
            seen.add(label)
            pts = np.array([[p.x, p.y, p.z] for p in lms], np.float32)
            hands.append(Hand(label, pts, handed[0].score))
        return hands

    def close(self):
        self.landmarker.close()


def draw_hand(frame, hand, color=(200, 200, 200)):
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in hand.pts]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 1, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 2, color, -1, cv2.LINE_AA)
