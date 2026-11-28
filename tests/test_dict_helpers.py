"""Tests for merge_stats_dicts (collection stat aggregation).

Regression for the AUDIT finding: booleans were summed as ints because the
`int` branch ran before the `bool` branch (bool is a subclass of int), so
collection sweep flags serialized as 1/2/... instead of staying boolean.
"""
from common.dict_helpers import merge_stats_dicts


def test_bools_are_ored_not_summed():
    t = {"flag": True}
    merge_stats_dicts(t, {"flag": True})
    assert t["flag"] is True  # not 2

    t = {"flag": False}
    merge_stats_dicts(t, {"flag": True})
    assert t["flag"] is True

    t = {"flag": False}
    merge_stats_dicts(t, {"flag": False})
    assert t["flag"] is False


def test_ints_still_sum():
    t = {"total": 10, "both": 5}
    merge_stats_dicts(t, {"total": 5, "both": 3})
    assert t["total"] == 15
    assert t["both"] == 8


def test_nested_sweep_flags_stay_boolean():
    t = {"sweep_flags": {"duplicates": True, "blurry": False}}
    merge_stats_dicts(t, {"sweep_flags": {"duplicates": True, "blurry": True}})
    assert t["sweep_flags"]["duplicates"] is True
    assert t["sweep_flags"]["blurry"] is True


def test_missing_key_is_copied():
    t = {"a": 1}
    merge_stats_dicts(t, {"b": {"x": 2}})
    assert t["b"] == {"x": 2}
    # deep-copied, not aliased
    t["b"]["x"] = 99
    assert t["a"] == 1
