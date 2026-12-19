class Instrument:
    """Interface every playable mode implements. Coordinates are normalised [0, 1]."""

    name = "Instrument"
    help = ""

    def update(self, hands, t):
        """Consume this frame's hands (list[Hand]) at monotonic time t."""

    def draw(self, frame, t):
        """Draw the instrument overlay onto the BGR frame in place."""

    def on_key(self, key):
        """Handle a key press. Return True if consumed."""
        return False

    def on_click(self, x, y):
        """Mouse click at normalised (x, y) - handy for testing without a camera."""

    def activate(self):
        """Called when this instrument becomes the current mode."""

    def deactivate(self):
        """Called when switching away (silence held notes, release the mic...)."""

    def status(self):
        """Short text shown in the HUD."""
        return ""

    def close(self):
        pass
