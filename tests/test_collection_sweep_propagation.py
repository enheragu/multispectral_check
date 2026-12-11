"""Regression: a sweep completed at collection level must propagate its sweep flag
to the cache of every child it went through, so the workspace table (which shows a sweep
done once every child with pairs did it) reflects it. All sweep types ride the same
`record_sweep_done` + `distribute_to_children` path — not just duplicates.
"""
import yaml

from config import get_config
from backend.services.collection import Collection


def _read_child_sweep(child_dir):
    data = yaml.safe_load((child_dir / get_config().dataset_cache_filename).read_text())
    return (data or {}).get("sweep_flags", {})


def test_distribute_propagates_all_sweep_flags_to_children(sample_collection):
    collection = Collection(sample_collection)
    assert collection.discover_children()

    collection.aggregate_from_children()  # the read each child save is based on
    for sweep in ("patterns", "quality"):
        collection.record_sweep_done(sweep, collection.child_dirs)
    collection.distribute_to_children(marks={}, calibration={}, overrides=set())

    for child in ("dataset_1", "dataset_2"):
        flags = _read_child_sweep(sample_collection / child)
        assert flags.get("patterns") is True
        assert flags.get("quality") is True


def test_distribute_only_sets_true_flags(sample_collection):
    # A child that already recorded 'duplicates' must keep it when a later collection
    # sweep records only 'patterns' (flags are raised, never reset to False).
    collection = Collection(sample_collection)
    assert collection.discover_children()
    child_dir = sample_collection / "dataset_1"
    (child_dir / get_config().dataset_cache_filename).write_text(
        yaml.safe_dump({"marks": {}, "sweep_flags": {"duplicates": True}})
    )

    collection.aggregate_from_children()  # the read each child save is based on
    collection.record_sweep_done("patterns", collection.child_dirs)
    collection.distribute_to_children(marks={}, calibration={}, overrides=set())

    flags = _read_child_sweep(child_dir)
    assert flags.get("duplicates") is True   # preserved, not reset by the False value
    assert flags.get("patterns") is True


def test_every_sweep_flag_is_aggregated_the_missing_one_too(sample_collection):
    # A collection carries each sweep flag of its children (all must have it), the missing-pair
    # sweep included: the session records that one too (run_missing_pair_sweep).
    for child in ("dataset_1", "dataset_2"):
        (sample_collection / child / get_config().dataset_cache_filename).write_text(yaml.safe_dump(
            {"marks": {}, "sweep_flags": {"duplicates": True, "missing": True, "quality": True,
                                          "patterns": False}}))
    collection = Collection(sample_collection)
    assert collection.discover_children()

    collection.aggregate_from_children()

    assert collection.sweep_flags == {"duplicates": True, "missing": True, "quality": True, "patterns": False}
