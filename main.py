"""Gesture Band - play instruments with your hands in front of a webcam.

Run:  .venv/bin/python main.py [--camera 0]
Switch instrument: snap your fingers - left hand = next, right hand = previous (or keys 1-5).
Keys: h toggle hand skeleton, n snap debug readout, q / Esc quit.
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")  # OpenCV's bundled Qt has no Wayland plugin
import cv2

from audio_engine import AudioEngine
from gestures import SnapDetector
from hand_tracker import Camera, HandTracker, draw_hand
from instruments.drums import DrumKit
from instruments.guitar import AirGuitar
from instruments.piano import Piano
from instruments.singing import Singing
from instruments.violin import Violin

ROOT = Path(__file__).parent
WINDOW = "Gesture Band"

MODES = [
    ("Drums", DrumKit),
    ("Air Guitar", AirGuitar),
    ("Piano", Piano),
    ("Violin", Violin),
    ("Singing", Singing),
]


def draw_hud(frame, mode_idx, instrument, fps, toast):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(frame, (0, 0), (w, 36), (20, 20, 20), -1)
    x = 12
    for i, (label, _) in enumerate(MODES):
        text = f"{i + 1} {label}"
        (tw, _), _ = cv2.getTextSize(text, font, 0.55, 1)
        if i == mode_idx:
            cv2.rectangle(frame, (x - 6, 4), (x + tw + 6, 32), (60, 160, 255), -1)
            color = (20, 20, 20)
        else:
            color = (230, 230, 230)
        cv2.putText(frame, text, (x, 24), font, 0.55, color, 1, cv2.LINE_AA)
        x += tw + 26
    right = f"{fps:4.0f} fps   {instrument.status()}"
    (tw, _), _ = cv2.getTextSize(right, font, 0.5, 1)
    cv2.putText(frame, right, (w - tw - 12, 24), font, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.rectangle(frame, (0, h - 28), (w, h), (20, 20, 20), -1)
    cv2.putText(frame, instrument.help + "  |  snap to switch  h skeleton  q quit", (12, h - 9), font, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    if toast and time.monotonic() < toast[1]:
        (tw, th), _ = cv2.getTextSize(toast[0], font, 0.8, 2)
        org = ((w - tw) // 2, h // 2)
        cv2.rectangle(frame, (org[0] - 16, org[1] - th - 16), (org[0] + tw + 16, org[1] + 16), (20, 20, 20), -1)
        cv2.putText(frame, toast[0], org, font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--audio-device", default=None, help="sounddevice output name or index")
    ap.add_argument("--blocksize", type=int, default=256, help="audio block size (lower = less latency)")
    args = ap.parse_args()

    device = int(args.audio_device) if args.audio_device and args.audio_device.isdigit() else args.audio_device
    engine = AudioEngine(blocksize=args.blocksize, device=device)
    engine.start()
    print(f"audio -> {engine.device_name}, output latency ~{engine.latency_ms:.0f} ms")

    camera = Camera(args.camera, args.width, args.height)
    tracker = HandTracker(ROOT / "models" / "hand_landmarker.task")

    # everything is built up front (sounds rendered once) so switching is instant
    print("loading instruments...")
    instruments = [factory(engine) for _, factory in MODES]
    mode_idx, toast = 0, None
    instruments[0].activate()

    def switch_to(idx):
        nonlocal mode_idx, toast
        if idx != mode_idx:
            instruments[mode_idx].deactivate()
            mode_idx = idx
            instruments[idx].activate()
        toast = (MODES[idx][0], time.monotonic() + 0.8)

    def step(delta):
        """Next (+1) / previous (-1) instrument, wrapping around."""
        switch_to((mode_idx + delta) % len(MODES))
    snaps = SnapDetector()
    show_skeleton = True
    snap_debug = False
    fps, last = 0.0, time.monotonic()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, args.width, args.height)

    def on_mouse(event, x, y, flags, frame_size):
        if event == cv2.EVENT_LBUTTONDOWN and frame_size["w"]:
            instruments[mode_idx].on_click(x / frame_size["w"], y / frame_size["h"])

    frame_size = {"w": 0, "h": 0}
    cv2.setMouseCallback(WINDOW, on_mouse, frame_size)

    try:
        while True:
            frame, t = camera.read()
            if frame is None:
                print("camera timed out")
                continue
            frame = cv2.flip(frame, 1)  # mirror: move right, see right
            frame_size["h"], frame_size["w"] = frame.shape[:2]

            hands = tracker.process(frame, t)
            snapper = snaps.update(hands, t)
            if snapper:
                step(1 if snapper == "Left" else -1)
            instrument = instruments[mode_idx]
            instrument.update(hands, t)

            if show_skeleton:
                for hand in hands:
                    draw_hand(frame, hand)
            now = time.monotonic()
            instrument.draw(frame, now)
            snaps.draw(frame, snap_debug)
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            draw_hud(frame, mode_idx, instrument, fps, toast)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 255:
                continue
            if ord("1") <= key <= ord(str(len(MODES))):
                switch_to(key - ord("1"))
            elif key == ord("h"):
                show_skeleton = not show_skeleton
            elif key == ord("n"):
                snap_debug = not snap_debug
            else:
                instrument.on_key(key)
    except KeyboardInterrupt:
        pass
    finally:
        for inst in instruments:
            inst.close()
        tracker.close()
        camera.release()
        engine.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
