"""The app's config folder was renamed (the old name was misspelled). The first run copies the old
folder, so nobody loses their preferences and recent datasets; the old folder is kept."""
from pathlib import Path

import yaml

import backend.utils.cache as cache_mod


def test_preferences_are_copied_from_the_old_folder_once(tmp_path: Path, monkeypatch):
    old, new = tmp_path / "multiespectral_viewer", tmp_path / "multispectral_viewer"
    old.mkdir()
    (old / "cache.yaml").write_text(yaml.safe_dump({"preferences": {"workspace_dir": "/data/ws"}}))
    monkeypatch.setattr(cache_mod, "_LEGACY_CACHE_DIR", old)
    monkeypatch.setattr(cache_mod, "CACHE_DIR", new)
    monkeypatch.setattr(cache_mod, "CACHE_FILE", new / "cache.yaml")

    cache = cache_mod.load_cache()

    assert cache.get("preferences", {}).get("workspace_dir") == "/data/ws"
    assert (new / "cache.yaml").exists() and (old / "cache.yaml").exists()
    # Later changes in the old folder are not copied again.
    (old / "cache.yaml").write_text(yaml.safe_dump({"preferences": {"workspace_dir": "/other"}}))
    assert cache_mod.load_cache().get("preferences", {}).get("workspace_dir") == "/data/ws"
