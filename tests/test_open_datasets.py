"""open_datasets: the side-effect-free enumeration of the datasets under a root.

CLIs and batch runners list their targets with it, so it must classify a dataset, a
collection (flat or nested) and a workspace root the same way the GUI does, filter by glob,
and never write anything: not in the tree, not in the global app cache.
"""
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Tuple

import pytest

from backend.dataset_layout import discover_workspace
from backend.services.collection import Collection, DatasetRef, open_datasets
from viewer_harness import make_dataset


def _snapshot(root: Path) -> Dict[str, Tuple[int, int]]:
    """Map every file and folder under root to (mtime_ns, size)."""
    snapshot = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            path = Path(dirpath) / name
            stat = path.stat()
            snapshot[path.relative_to(root).as_posix()] = (stat.st_mtime_ns, stat.st_size)
    return snapshot


def _keys(refs):
    return [ref.key for ref in refs]


@pytest.fixture
def workspace(tmp_path):
    """ws/solo (standalone dataset), ws/col/{x,y} (flat collection), ws/deep/grp/z (nested)."""
    ws = tmp_path / "ws"
    make_dataset(ws / "solo", ["s1", "s2"])
    make_dataset(ws / "col" / "x", ["x1"])
    make_dataset(ws / "col" / "y", ["y1", "y2"])
    make_dataset(ws / "deep" / "grp" / "z", ["seq/z1"])
    return ws


def test_lone_dataset_gives_one_ref_with_empty_key(workspace):
    refs = open_datasets(workspace / "solo")
    assert len(refs) == 1
    ref = refs[0]
    assert isinstance(ref, DatasetRef)
    assert ref.key == ""
    assert ref.path == workspace / "solo"
    assert ref.loader.image_bases == ["s1", "s2"]


def test_labelled_dataset_gives_one_ref(tmp_path):
    ds = make_dataset(tmp_path / "ds", ["a1"])
    # labels/{lwir,visible} look like a child dataset but the name is reserved.
    (ds / "labels" / "lwir").mkdir(parents=True)
    (ds / "labels" / "visible").mkdir(parents=True)
    (ds / "labels" / "visible" / "a1.yaml").write_text("annotations: []\n", encoding="utf-8")
    refs = open_datasets(ds)
    assert _keys(refs) == [""]
    assert refs[0].loader.image_bases == ["a1"]


def test_flat_collection_gives_one_ref_per_child(workspace):
    refs = open_datasets(workspace / "col")
    assert _keys(refs) == ["x", "y"]
    assert [ref.path for ref in refs] == [workspace / "col" / "x", workspace / "col" / "y"]
    assert refs[1].loader.image_bases == ["y1", "y2"]


def test_nested_collection_keys_are_relative_posix_paths(workspace):
    refs = open_datasets(workspace / "deep")
    assert _keys(refs) == ["grp/z"]
    assert refs[0].loader.image_bases == ["seq/z1"]


def test_workspace_root_lists_standalone_datasets_and_collection_children(workspace):
    assert _keys(open_datasets(workspace)) == ["col/x", "col/y", "deep/grp/z", "solo"]


def test_dataset_with_child_datasets_lists_only_its_children(workspace):
    """ws/parent is a dataset holding ws/parent/child (and ws/col/x holds col/x/sub): both APIs
    list the children only, at the workspace root and at the parent itself."""
    make_dataset(workspace / "parent", ["p1"])
    make_dataset(workspace / "parent" / "child", ["c1"])
    make_dataset(workspace / "col" / "x" / "sub", ["n1"])
    listed = [workspace / key for key in _keys(open_datasets(workspace))]
    assert listed == discover_workspace(workspace).dataset_dirs()
    assert _keys(open_datasets(workspace)) == ["col/x/sub", "col/y", "deep/grp/z", "parent/child", "solo"]
    assert _keys(open_datasets(workspace / "parent")) == ["child"]
    assert _keys(open_datasets(workspace / "col")) == ["x/sub", "y"]
    assert _keys(open_datasets(workspace / "col" / "x")) == ["sub"]


def test_child_whose_pairs_are_all_trashed_is_kept(workspace):
    child = workspace / "col" / "y"
    for channel in ("lwir", "visible"):
        trash = child / "to_delete" / channel
        trash.mkdir(parents=True)
        for path in (child / channel).iterdir():
            path.rename(trash / path.name)
    refs = open_datasets(workspace / "col")
    assert _keys(refs) == ["x", "y"]
    assert refs[1].loader.image_bases == []


def test_glob_patterns_match_key_or_folder_name(workspace):
    assert _keys(open_datasets(workspace, ["col/*"])) == ["col/x", "col/y"]
    assert _keys(open_datasets(workspace, ["z"])) == ["deep/grp/z"]
    assert _keys(open_datasets(workspace, ["so*", "deep/*"])) == ["deep/grp/z", "solo"]
    assert open_datasets(workspace, ["nomatch"]) == []
    assert _keys(open_datasets(workspace / "solo", ["solo"])) == [""]
    assert open_datasets(workspace / "solo", ["other"]) == []


def test_missing_root_raises(tmp_path):
    with pytest.raises(ValueError):
        open_datasets(tmp_path / "missing")


def test_child_refs_match_discovered_children(workspace):
    collection = Collection(workspace / "col")
    assert collection.discover_children()
    refs = collection.child_refs()
    assert {ref.key: ref.path for ref in refs} == collection.child_dirs
    assert collection.resolve("y/y1").child_key == refs[1].key
    assert collection.get_image_path("y/y1", "lwir") == refs[1].loader.get_image_path("y1", "lwir")


def test_enumeration_writes_nothing(workspace, tmp_path):
    before = _snapshot(tmp_path)
    for root in (workspace, workspace / "col", workspace / "deep", workspace / "solo"):
        open_datasets(root)
    assert _snapshot(tmp_path) == before
    home = Path(os.environ["HOME"])
    assert not list(home.rglob("cache.yaml"))


def test_import_and_enumeration_need_no_qapplication(workspace):
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from backend.services.collection import open_datasets\n"
        "refs = open_datasets(Path(sys.argv[1]))\n"
        "from PyQt6.QtCore import QCoreApplication\n"
        "assert QCoreApplication.instance() is None\n"
        "print(','.join(ref.key for ref in refs))\n"
    )
    src = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ, PYTHONPATH=str(src))
    result = subprocess.run([sys.executable, "-c", code, str(workspace)],
                            capture_output=True, text=True, env=env, check=True)
    assert result.stdout.strip().splitlines()[-1] == "col/x,col/y,deep/grp/z,solo"
