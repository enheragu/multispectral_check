"""Collections whose child keys and image bases contain '/': one resolver routes them all.

A collection base is "<child key>/<local base>". The child key is the child's folder relative to
the collection ("a/b" for col/a/b) and the local base keeps the image subfolder ("seq1/b1" for
lwir/seq1/b1.png), so the longest matching child key decides the split.
"""
from pathlib import Path

import pytest
import yaml

from backend.dataset_layout import split_namespaced_base
from backend.dataset_loader import DatasetLoader
from backend.services.cache_service import load_dataset_cache_file
from backend.services.collection import Collection, ResolvedBase
from backend.services.labels.label_service import LabelService
from common.provenance import sweep_origin
from config import get_config
from viewer_harness import isolate_app_home, make_dataset


def _cache_file(ds: Path) -> Path:
    return ds / get_config().dataset_cache_filename


def _write_cache(ds: Path, entry: dict) -> None:
    _cache_file(ds).write_text(yaml.safe_dump(entry), encoding="utf-8")


def _read_cache(ds: Path) -> dict:
    """The dataset entry as the child loads it (a child left unchanged may have no file)."""
    return load_dataset_cache_file(_cache_file(ds))[0]


@pytest.fixture
def nested(tmp_path):
    """col/a/b (child key 'a/b') with a nested base seq1/b1, and col/c with a flat base."""
    col = tmp_path / "col"
    make_dataset(col / "a" / "b", ["seq1/b1", "b2"])
    make_dataset(col / "c", ["c1"])
    return col


def test_split_namespaced_base_takes_the_longest_child_key():
    keys = ["a", "a/b", "night/c"]
    assert split_namespaced_base("a/b/seq1/b1", keys) == ("a/b", "seq1/b1")
    assert split_namespaced_base("a/x", keys) == ("a", "x")
    assert split_namespaced_base("night/c/000001", keys) == ("night/c", "000001")
    assert split_namespaced_base("ab/x", keys) is None  # a key is matched up to its '/'
    assert split_namespaced_base("a/b", ["a/b"]) is None  # no local base
    assert split_namespaced_base("x1", keys) is None


def test_resolve_and_image_access_for_a_nested_child_and_base(nested):
    col = Collection(nested)
    assert col.discover_children()
    assert sorted(col.child_dirs) == ["a/b", "c"]
    assert "a/b/seq1/b1" in col.image_bases

    assert col.resolve("a/b/seq1/b1") == ResolvedBase("a/b", nested / "a" / "b", "seq1/b1")
    assert col.resolve("c/c1") == ResolvedBase("c", nested / "c", "c1")
    assert col.get_image_path("a/b/seq1/b1", "lwir") == nested / "a" / "b" / "lwir" / "seq1" / "b1.png"
    assert col.resolve("a/b/b2").child_key == "a/b"
    assert col.get_image_path("a/b/b2", "lwir") == nested / "a" / "b" / "lwir" / "b2.png"
    child = DatasetLoader(str(nested / "a" / "b"))
    assert child.load_dataset()
    assert col.get_metadata("a/b/seq1/b1", "lwir") == child.get_metadata("seq1/b1", "lwir")


def test_unresolvable_base_is_refused(nested):
    col = Collection(nested)
    assert col.discover_children()
    assert col.resolve("zz/b1") is None
    assert col.get_image_path("zz/b1", "lwir") is None
    assert col.resolve("b1") is None
    assert col.delete_entry("zz/b1", {"reason": "blurry", "auto": False}) is False


def test_label_write_lands_in_the_nested_child(nested):
    service = LabelService()
    col = Collection(nested)
    assert col.discover_children()
    service.open(nested, col)

    service.add_manual("a/b/seq1/b1", "visible", "person", (0.5, 0.5, 0.2, 0.3), {})
    saved = nested / "a" / "b" / "labels" / "visible" / "seq1" / "b1.yaml"
    assert saved.is_file()
    assert [a["class_id"] for a in yaml.safe_load(saved.read_text())["annotations"]] == ["person"]
    assert not (nested / "labels").exists()


def test_label_write_for_an_unknown_child_is_refused(nested):
    service = LabelService()
    col = Collection(nested)
    assert col.discover_children()
    service.open(nested, col)

    with pytest.raises(KeyError):
        service.annotations("zz/b1", "visible")
    with pytest.raises(KeyError):
        service.add_manual("zz/b1", "visible", "person", (0.5, 0.5, 0.2, 0.3), {})
    assert not (nested / "labels").exists()
    assert not (nested / "zz").exists()


def test_distribute_writes_nested_marks_into_the_nested_child(nested):
    col = Collection(nested)
    assert col.discover_children()

    col.aggregate_from_children()  # the read each child save is based on
    col.distribute_to_children(
        marks={"a/b/seq1/b1": {"reason": "blurry", "auto": True}},
        calibration={"a/b/b2": {"auto": True, "results": {"lwir": True, "visible": True}}},
        overrides=set(),
        sweep_flags={},
    )

    ab = _read_cache(nested / "a" / "b")
    assert ab["marks"] == {"seq1/b1": {"reason": "blurry", "auto": True}}
    assert ab["calibration"]["b2"]["results"] == {"lwir": True, "visible": True}
    assert _read_cache(nested / "c")["marks"] == {}


def test_distribute_ignores_unresolvable_bases(nested):
    _write_cache(nested / "c", {"marks": {"c1": {"reason": "user_marked", "auto": False}}})
    col = Collection(nested)
    assert col.discover_children()

    col.aggregate_from_children()  # the read each child save is based on
    col.distribute_to_children(
        marks={"c/c1": {"reason": "user_marked", "auto": False}, "zz/c1": {"reason": "blurry", "auto": True}},
        calibration={"zz/c1": {"auto": True}},
        overrides=set(),
        sweep_flags={},
    )

    c = _read_cache(nested / "c")
    assert c["marks"] == {"c1": {"reason": "user_marked", "auto": False}}
    assert c["calibration"] == {}


def test_dataset_holding_a_child_dataset_is_not_a_child(tmp_path):
    # Dataset 'a' holds dataset 'a/b': 'a' is a collection, so only 'a/b' is a child, no two
    # child keys can share a base ("a" + "b/x" vs "a/b" + "x"), and 'a's own cache is untouched.
    col_dir = tmp_path / "col"
    make_dataset(col_dir / "a", ["a1"])
    make_dataset(col_dir / "a" / "b", ["x"])
    _write_cache(col_dir / "a", {"marks": {"b/x": {"reason": "user_marked", "auto": False}}})
    col = Collection(col_dir)
    assert col.discover_children()
    assert sorted(col.child_dirs) == ["a/b"]

    col.aggregate_from_children()  # the read each child save is based on
    col.distribute_to_children(marks={}, calibration={}, overrides=set(), sweep_flags={})

    assert _read_cache(col_dir / "a")["marks"] == {"b/x": {"reason": "user_marked", "auto": False}}


def test_collection_session_keeps_a_manual_mark_on_a_nested_base(nested, tmp_path, monkeypatch):
    """The probe scenario: opening and saving the collection keeps the child's nested-base mark."""
    from backend.services.dataset_session import DatasetSession

    isolate_app_home(tmp_path, monkeypatch)
    _write_cache(nested / "a" / "b", {"marks": {"seq1/b1": {"reason": "user_marked", "auto": False}}})

    session = DatasetSession()
    assert session.load_collection(nested)
    assert session.state.cache_data["marks"]["a/b/seq1/b1"]["reason"] == "user_marked"
    session.state.set_mark_reason("c/c1", "blurry", "blurry", origin=sweep_origin("quality"))
    session.mark_cache_dirty()
    session.distribute_to_children()

    marks = _read_cache(nested / "a" / "b")["marks"]
    assert marks["seq1/b1"]["reason"] == "user_marked"
    assert not marks["seq1/b1"].get("auto", False)
    assert _read_cache(nested / "c")["marks"]["c1"]["reason"] == "blurry"
