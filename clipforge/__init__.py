"""clipforge: cut a clip from a video and turn it into a 1080x1920 vertical video."""

__version__ = "0.1.0"


class ClipforgeError(Exception):
    """An error we expect and can explain to the user (no traceback shown)."""

    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message)
        self.message = message
        self.hint = hint
