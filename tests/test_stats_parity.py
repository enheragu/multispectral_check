"""One derivation of the mark and calibration statistics: the viewer's stats panel and the
workspace table show the same numbers for the same dataset or collection.

Both come from summary_derivation (derive_stats), so automatic and manual marks are split by
each mark's own auto flag (a manual duplicate is manual, an automatic pattern match is
automatic), and every candidate with interpolated corners counts as interp, whatever its
detections.
"""
import re
from pathlib import Path

import pytest
import yaml

from backend.services.dataset_session import DatasetSession
from backend.services.workspace_inspector import invalidate_workspace_cache, scan_workspace
from config import get_config
from frontend.widgets.stats_panel import StatsPanel
from viewer_harness import isolate_app_home, make_dataset

_NO_OUTLIER = {"lwir": False, "visible": False, "stereo": False}


def _candidate(auto: bool, lwir: bool, visible: bool, *, interp: bool = False, outlier=None) -> dict:
    return {"auto": auto, "results": {"lwir": lwir, "visible": visible}, "has_interp": interp,
            "outlier": dict(outlier or _NO_OUTLIER)}


def _write_entry(ds: Path, marks: dict, calibration: dict) -> None:
    (ds / get_config().dataset_cache_filename).write_text(yaml.safe_dump({
        "marks": marks, "calibration": calibration, "overrides": [], "archived": {},
        "sweep_flags": {"duplicates": True}, "note": "",
    }), encoding="utf-8")


# 3 automatic pattern marks, a manual duplicate, a manual blurry and an automatic blurry; an
# automatic candidate found in LWIR only with interpolated corners, a manual one in both
# channels (an LWIR outlier), an automatic one in neither, and a stereo outlier.
_MARKS = {
    "a": {"reason": "pattern:logo", "auto": True},
    "b": {"reason": "pattern:logo", "auto": True},
    "c": {"reason": "pattern:logo", "auto": True},
    "d": {"reason": "duplicate", "auto": False},
    "e": {"reason": "blurry", "auto": False},
    "f": {"reason": "blurry", "auto": True},
}
_CALIBRATION = {
    "g": _candidate(True, True, False, interp=True),
    "h": _candidate(False, True, True, outlier={"lwir": True, "visible": False, "stereo": False}),
    "i": _candidate(True, False, False),
    "j": _candidate(True, True, True, outlier={"lwir": False, "visible": False, "stereo": True}),
}
_BASES = list("abcdefghij")


def _panel_numbers(session: DatasetSession) -> dict:
    panel = StatsPanel()
    panel.update_stats(session, session.state)
    text = {name: re.sub("<[^>]+>", "", getattr(panel, name).text()) for name in (
        "label_marked", "label_detected", "label_calibration_manual", "label_calibration_auto",
        "label_outliers_manual", "label_outliers_auto")}

    def calibration(line: str) -> tuple:
        interp = re.search(r"(\d+) interp", line)
        return (int(re.search(r"calibration: (\d+)", line).group(1)),
                int(re.search(r"both:? (\d+)", line).group(1)),
                int(re.search(r"partial:? (\d+)", line).group(1)),
                int(re.search(r"none:? (\d+)", line).group(1)),
                int(interp.group(1)) if interp else 0)

    return {
        "manual": int(re.search(r"Manual marks: (\d+)", text["label_marked"]).group(1)),
        "auto": int(re.search(r"Auto marks: (\d+)", text["label_detected"]).group(1)),
        "calibration_manual": calibration(text["label_calibration_manual"]),
        "calibration_auto": calibration(text["label_calibration_auto"]),
        "outliers": tuple(int(n) for n in re.findall(r"\d+", text["label_outliers_manual"] + " "
                                                      + text["label_outliers_auto"])),
    }


def _table_numbers(stats) -> dict:
    def calibration(kind: str) -> tuple:
        counts = stats.get(f"calibration.{kind}", {})
        both, partial, none = (counts.get(k, 0) for k in ("both", "partial", "none"))
        return (both + partial + none, both, partial, none, counts.get("interp", 0))

    outliers = stats.get("calibration.outlier", {})
    return {
        "manual": stats.tagged_manual,
        "auto": stats.tagged_auto,
        "calibration_manual": calibration("user"),
        "calibration_auto": calibration("auto"),
        "outliers": (outliers["lwir"], outliers["visible"], outliers["stereo"]),
    }


_EXPECTED = {
    "manual": 2,  # the duplicate and the blurry set by hand
    "auto": 4,  # three pattern matches and a blurry
    "calibration_manual": (1, 1, 0, 0, 0),
    "calibration_auto": (3, 1, 1, 1, 1),  # the partial one with interpolated corners counts
    "outliers": (1, 0, 1),  # LWIR, visible, stereo
}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    isolate_app_home(tmp_path, monkeypatch)
    ws = tmp_path / "ws"
    yield ws
    invalidate_workspace_cache(ws)


def test_the_viewer_and_the_workspace_table_count_a_dataset_alike(workspace):
    ds = make_dataset(workspace / "ds", _BASES)
    _write_entry(ds, _MARKS, _CALIBRATION)

    [row] = scan_workspace(workspace)
    session = DatasetSession()
    try:
        assert session.load(ds)
        panel = _panel_numbers(session)
    finally:
        session.reset_state()

    assert _table_numbers(row.stats) == _EXPECTED
    assert panel == _EXPECTED


def test_the_viewer_and_the_workspace_table_count_a_collection_alike(workspace):
    first = make_dataset(workspace / "col" / "s1", _BASES[:5])
    second = make_dataset(workspace / "col" / "s2", _BASES[5:])
    _write_entry(first, {base: _MARKS[base] for base in "abcde"}, {})
    _write_entry(second, {"f": _MARKS["f"]}, _CALIBRATION)

    rows = {info.name: info for info in scan_workspace(workspace)}
    session = DatasetSession()
    try:
        assert session.load_collection(workspace / "col")
        panel = _panel_numbers(session)
    finally:
        session.reset_state()

    assert _table_numbers(rows["col"].stats) == _EXPECTED
    assert panel == _EXPECTED
