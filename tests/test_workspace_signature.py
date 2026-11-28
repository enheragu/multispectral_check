"""Regression: the workspace-table cache signature must track the dataset cache file.

Marks / sweep-flag / calibration changes rewrite .image_labels.yaml without moving any
image, so if the signature only watched folder mtimes the workspace table would serve a
stale row until an unrelated file move or an explicit invalidation.
"""
import os

from config import get_config
from backend.services.workspace_inspector import _dataset_signature


def test_dataset_signature_includes_cache_file(tmp_path):
    ds = tmp_path / "ds"
    (ds / "lwir").mkdir(parents=True)
    (ds / "visible").mkdir()
    cache = ds / get_config().dataset_cache_filename
    cache.write_text("marks: {}\n")

    # Set the cache mtime far in the future so it dominates max(mtimes): if the signature
    # includes the cache file, the result equals this value; if it ignored the cache file
    # (the old behaviour) it would be the much smaller directory mtime.
    future = 10_000_000_000.0  # ~year 2286
    os.utime(cache, (future, future))

    assert _dataset_signature(ds) == future
