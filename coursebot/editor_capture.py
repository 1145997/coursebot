"""Read one native editor viewport from a fresh, unchanged foreground window."""
from __future__ import annotations

from collections.abc import Callable
import math


def read_editor_frame_value(bounds, *, frame_provider: Callable,
                            context_provider: Callable, value_reader: Callable) -> str | None:
    """Context is (hwnd, left, top, width, height, dpi); unknown never means empty."""
    before = context_provider()
    if not before or len(before) != 6:
        return None
    try:
        if len(bounds) != 4 or any(isinstance(v, bool) or not math.isfinite(float(v)) for v in bounds):
            return None
        # Native UIA physical rectangles must not be expanded to admit clipped text.
        x0, y0, x1, y1 = [int(v) for v in bounds]
        if any(float(v) != n for v, n in zip(bounds, (x0, y0, x1, y1))):
            return None
        _, left, top, width, height, _ = before
        if not (left <= x0 < x1 <= left+width and top <= y0 < y1 <= top+height):
            return None
        frame = frame_provider()
        if ((frame.left, frame.top, frame.width, frame.height) != (left, top, width, height)
                or context_provider() != before):
            return None
        crop = frame.image[y0-top:y1-top, x0-left:x1-left].copy()
        value = value_reader(crop)
        return value if isinstance(value, str) and context_provider() == before else None
    except (TypeError, ValueError, IndexError, AttributeError):
        return None
