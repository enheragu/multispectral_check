"""Dataset › Detect delete candidates › Run pattern sweep (PatternSweepRunnable).

The runnable used to pass an argument that tqdm rejects, so with any pattern loaded the
sweep always ended in "failed" before matching a single image.
"""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from backend.services.pattern_sweep import PatternSweepRunnable


def test_pattern_sweep_matches_an_image_of_a_pattern(tmp_path):
    pattern = np.zeros((64, 64, 3), np.uint8)
    pattern[16:48, 16:48] = 255
    patterns_dir = tmp_path / "patterns"
    patterns_dir.mkdir()
    cv2.imwrite(str(patterns_dir / "square.png"), pattern)
    image = tmp_path / "b1.png"
    cv2.imwrite(str(image), pattern)

    runnable = PatternSweepRunnable([("b1", image, image)], patterns_dir=patterns_dir, threshold=0.85)
    finished, failed = [], []
    runnable.signals.finished.connect(lambda matched, total: finished.append((matched, total)))
    runnable.signals.failed.connect(failed.append)
    runnable.run()

    assert failed == []
    assert finished == [({"b1": "square.png"}, 1)]
