"""Synthetic chessboard images for the tests that run the real OpenCV detection."""
from pathlib import Path

import cv2
import numpy as np


def make_chessboard(path: Path, squares: int = 8, sq_px: int = 40, border: int = 40) -> None:
    """Write a clean checkerboard PNG with a quiet white border.

    ``squares`` x ``squares`` squares -> (squares-1) x (squares-1) inner corners.
    """
    board = np.zeros((squares * sq_px, squares * sq_px), np.uint8)
    for r in range(squares):
        for c in range(squares):
            if (r + c) % 2 == 0:
                board[r * sq_px:(r + 1) * sq_px, c * sq_px:(c + 1) * sq_px] = 255
    img = np.full((squares * sq_px + 2 * border, squares * sq_px + 2 * border), 255, np.uint8)
    img[border:border + squares * sq_px, border:border + squares * sq_px] = board
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
