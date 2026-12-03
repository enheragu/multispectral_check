"""Helpers for duplicate detection based on perceptual image signatures."""
from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Sequence

import cv2

from config import get_config

if TYPE_CHECKING:
    from backend.services.image_source import ImageSource

SignatureCache = Dict[str, Dict[str, Optional[bytes]]]

# Failed bases named in the incomplete-sweep summary; the rest are counted, not listed.
FAILED_BASES_SHOWN = 3


def image_signature(
    source: "ImageSource", base: str, channel: str, size: Optional[int] = None
) -> Optional[bytes]:
    """Return a compact grayscale signature of the image of base in a channel.

    The image is read through source.read_image. A missing image (a missing pair) has no
    signature and returns None. An image that exists but cannot be decoded raises ValueError, so
    the sweep reports that image as failed instead of recording itself as complete.
    """
    if size is None:
        size = get_config().signature_size
    if source.get_image_path(base, channel) is None:
        return None
    gray = source.read_image(base, channel, gray=True)
    if gray is None:
        raise ValueError(f"cannot decode the {channel} image of {base}")
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).tobytes()


def incomplete_sweep_message(failed: Sequence[str], total: int, sweep: str = "Duplicate") -> str:
    """Summary of a sweep (duplicate by default, or "Quality") in which the images of some bases
    could not be read."""
    ordered = sorted(failed)
    shown = ", ".join(ordered[:FAILED_BASES_SHOWN])
    if len(ordered) > FAILED_BASES_SHOWN:
        shown += ", …"
    return f"{sweep} sweep incomplete: {len(ordered)} of {total} image(s) failed ({shown})."


def signature_distance(sig_a: bytes, sig_b: bytes) -> float:
    """Return a normalized distance in [0,1] between two signatures."""
    if len(sig_a) != len(sig_b) or not sig_a:
        return 1.0
    total = sum(abs(a - b) for a, b in zip(sig_a, sig_b))
    return total / (len(sig_a) * 255)


def store_signature(cache: SignatureCache, base: str, type_dir: str, signature: Optional[bytes]) -> None:
    """Persist the signature for a given base/type pair inside the cache."""
    cache.setdefault(base, {})[type_dir] = signature


def get_signature(cache: SignatureCache, base: str, type_dir: str) -> Optional[bytes]:
    """Fetch a signature from the cache, if present (bases may contain '.')."""
    return cache.get(base, {}).get(type_dir)
