#!/usr/bin/env python3
"""One-time migration: add has_interp flag to .image_labels.yaml cache entries.

Reads calibration/*.yaml files for each dataset, checks for *_meta keys,
and updates .image_labels.yaml accordingly. Safe to re-run (idempotent).

Usage:
    python scripts/migrate_interp_flags.py /path/to/dataset_or_collection
"""
import sys
from pathlib import Path

import yaml


CACHE_FILE = ".image_labels.yaml"
CALIB_DIR = "calibration"


def has_meta(corners_yaml: Path) -> bool:
    try:
        with open(corners_yaml) as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            return False
        return data.get("lwir_meta") is not None or data.get("visible_meta") is not None
    except Exception:
        return False


def migrate_dataset(dataset_path: Path) -> int:
    calib_dir = dataset_path / CALIB_DIR
    if not calib_dir.is_dir():
        return 0

    interp_bases = {
        f.stem for f in calib_dir.glob("*.yaml") if has_meta(f)
    }
    if not interp_bases:
        return 0

    cache_path = dataset_path / CACHE_FILE
    if not cache_path.exists():
        print(f"  [skip] no cache file in {dataset_path.name}")
        return 0

    with open(cache_path) as f:
        cache = yaml.safe_load(f) or {}

    calibration = cache.get("calibration", {})
    if not isinstance(calibration, dict):
        print(f"  [skip] calibration not a dict in {dataset_path.name}")
        return 0

    updated = 0
    for base in interp_bases:
        entry = calibration.get(base)
        if isinstance(entry, dict) and not entry.get("has_interp"):
            entry["has_interp"] = True
            updated += 1

    if updated:
        cache["calibration"] = calibration
        with open(cache_path, "w") as f:
            yaml.dump(cache, f, default_flow_style=False, allow_unicode=True)
        print(f"  {dataset_path.name}: set has_interp=true for {updated} entries")

    return updated


def migrate(root: Path) -> None:
    # Detect collection: child dirs that have lwir/ and visible/ subdirs
    children = [
        c for c in root.iterdir()
        if c.is_dir() and (c / "lwir").is_dir() and (c / "visible").is_dir()
    ]

    if children:
        print(f"Collection: {root.name} ({len(children)} datasets)")
        total = sum(migrate_dataset(c) for c in sorted(children))
        print(f"Total updated: {total}")
    else:
        print(f"Dataset: {root.name}")
        migrate_dataset(root)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python scripts/migrate_interp_flags.py <dataset_or_collection_path>")
        sys.exit(1)
    migrate(Path(sys.argv[1]))
