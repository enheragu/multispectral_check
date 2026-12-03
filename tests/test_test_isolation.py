"""Every test runs with HOME and the global app cache inside its own temporary folder,
so no test reads or writes the developer's real ~/.config/multispectral_viewer."""
import os
from pathlib import Path

import backend.utils.cache as cache_mod


def test_home_and_global_cache_resolve_under_the_test_tmp_dir(tmp_path: Path):
    for path in (Path(os.environ["HOME"]), Path.home(), cache_mod.CACHE_DIR,
                 cache_mod.CACHE_FILE, cache_mod._LEGACY_CACHE_DIR):
        assert path.is_relative_to(tmp_path), path


def test_saving_the_global_cache_writes_inside_the_test_tmp_dir(tmp_path: Path):
    cache_mod.save_cache(cache_mod.load_cache())

    assert cache_mod.CACHE_FILE.is_file()
    assert cache_mod.CACHE_FILE.is_relative_to(tmp_path)
