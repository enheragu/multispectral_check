"""scripts/docs/workspace_copy.py: the workspace copies the documentation captures open leave
out the source's pending suggestions, autolabel run registry, locks and conflict copies."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "docs"))

from config import get_config  # noqa: E402
from workspace_copy import copy_workspace, link_images_copy_rest  # noqa: E402


def _make_source(root: Path) -> Path:
    """A workspace with one dataset holding run-time state next to the data the captures need."""
    config = get_config()
    dataset = root / "ws" / "set1"
    for channel in ("lwir", "visible"):
        (dataset / channel).mkdir(parents=True)
        (dataset / channel / "000001.png").write_bytes(b"png")
    labels = dataset / config.labels_dir
    (labels / "lwir").mkdir(parents=True)
    (labels / "lwir" / "000001.yaml").write_text("boxes: []\n")
    (labels / config.suggestions_dir / "lwir").mkdir(parents=True)
    (labels / config.suggestions_dir / "x.yaml").write_text("pending: []\n")
    (labels / config.autolabel_runs_filename).write_text("runs: {}\n")
    (dataset / config.dataset_lock_filename).write_text("")
    (dataset / config.dataset_cache_filename).write_text("marks: {}\n")
    (dataset / f"{config.dataset_cache_filename}{config.dataset_conflict_infix}20261202-120000").write_text("x\n")
    return root / "ws"


def _excluded(copy: Path) -> list:
    config = get_config()
    labels = copy / "set1" / config.labels_dir
    return [labels / config.suggestions_dir, labels / config.autolabel_runs_filename,
            copy / "set1" / config.dataset_lock_filename,
            copy / "set1" / f"{config.dataset_cache_filename}{config.dataset_conflict_infix}20261202-120000"]


@pytest.mark.parametrize("copy", [copy_workspace, link_images_copy_rest])
def test_copy_leaves_out_runtime_state(tmp_path, copy):
    config = get_config()
    source = _make_source(tmp_path)
    target = tmp_path / "copy"
    copy(source, target)

    for path in _excluded(target):
        assert not path.exists(), path
    assert (target / "set1" / config.dataset_cache_filename).read_text() == "marks: {}\n"
    assert (target / "set1" / config.labels_dir / "lwir" / "000001.yaml").exists()
    for channel in ("lwir", "visible"):
        assert (target / "set1" / channel / "000001.png").read_bytes() == b"png"
    # The source is untouched.
    for path in _excluded(source.parent / "ws"):
        assert path.exists(), path


def test_link_copy_links_channel_images_only(tmp_path):
    config = get_config()
    source = _make_source(tmp_path)
    target = tmp_path / "copy"
    link_images_copy_rest(source, target)

    image = target / "set1" / "lwir" / "000001.png"
    assert image.is_symlink() and image.resolve() == (source / "set1" / "lwir" / "000001.png").resolve()
    assert not (target / "set1" / config.dataset_cache_filename).is_symlink()
    assert not (target / "set1" / config.labels_dir / "lwir" / "000001.yaml").is_symlink()
