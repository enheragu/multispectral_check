"""Label helpers."""
from __future__ import annotations

from typing import Tuple


def class_color(cls_name) -> Tuple[int, int, int]:
    """Deterministic RGB colour from a class name (or anything stringable)."""
    name = cls_name if isinstance(cls_name, str) else str(cls_name)
    seed = sum(ord(c) for c in name) or 1
    r = (seed * 37) % 255
    g = (seed * 57) % 255
    b = (seed * 97) % 255
    return r, g, b

