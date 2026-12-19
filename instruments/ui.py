"""Drawing helpers shared by the instruments."""
import cv2


def centered_text(frame, text, center, scale, color, thickness=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    org = (center[0] - tw // 2, center[1] + th // 2)
    cv2.putText(frame, text, org, font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, org, font, scale, color, thickness, cv2.LINE_AA)


class Button:
    """Rectangular hover target in normalised coordinates."""

    def __init__(self, x0, y0, x1, y1, payload=None):
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.payload = payload

    def contains(self, x, y, margin=0.0):
        return self.x0 - margin <= x <= self.x1 + margin and self.y0 - margin <= y <= self.y1 + margin

    def center(self):
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2


def button_at(buttons, x, y, current=None, margin=0.015):
    """Button under (x, y). Keeps `current` while the point is within `margin` of it, so
    jitter on an edge doesn't flicker between hovered / not hovered."""
    for b in buttons:
        if b.contains(x, y):
            return b
    if current is not None and current.contains(x, y, margin):
        return current
    return None


def row_of_buttons(payloads, x0, x1, y0, y1, gap=0.012):
    width = (x1 - x0 - gap * (len(payloads) - 1)) / len(payloads)
    return [Button(x0 + i * (width + gap), y0, x0 + i * (width + gap) + width, y1, p)
            for i, p in enumerate(payloads)]
