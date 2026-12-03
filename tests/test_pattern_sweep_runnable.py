"""Dataset › Detect delete candidates › Run pattern sweep (PatternSweepRunnable).

The runnable used to pass an argument that tqdm rejects, so with any pattern loaded the
sweep always ended in "failed" before matching a single image.
"""
import cv2
import numpy as np

from backend.dataset_loader import DatasetLoader
from backend.services.pattern_sweep import PatternSweepRunnable


def test_pattern_sweep_matches_an_image_of_a_pattern(tmp_path):
    pattern = np.zeros((64, 64, 3), np.uint8)
    pattern[16:48, 16:48] = 255
    patterns_dir = tmp_path / "patterns"
    patterns_dir.mkdir()
    cv2.imwrite(str(patterns_dir / "square.png"), pattern)
    dataset = tmp_path / "ds"
    for channel in ("lwir", "visible"):
        (dataset / channel).mkdir(parents=True)
        cv2.imwrite(str(dataset / channel / "b1.png"), pattern)
    loader = DatasetLoader(str(dataset))
    assert loader.load_dataset()

    runnable = PatternSweepRunnable(loader, ["b1"], patterns_dir=patterns_dir, threshold=0.85)
    finished, failed = [], []
    runnable.signals.finished.connect(lambda matched, complete: finished.append((matched, complete)))
    runnable.signals.failed.connect(failed.append)
    runnable.run()

    assert failed == []
    assert finished == [({"b1": "square.png"}, True)]
