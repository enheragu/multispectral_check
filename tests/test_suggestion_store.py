"""SuggestionStore: the suggestion files and the autolabel run registry of a dataset."""
import os
import subprocess
import sys
import threading
import time

import pytest
import yaml

from backend.services.labels import suggestion_store as store_module
from backend.services.labels.label_types import (
    ChannelSuggestions,
    ImageSuggestions,
    Suggestion,
    SuggestionRun,
    SuggestionStatus,
)
from backend.services.labels.suggestion_store import SuggestionFileError, SuggestionStore
from common import yaml_utils
from lock_helpers import _env

PENDING, REJECTED = SuggestionStatus.PENDING, SuggestionStatus.REJECTED


def _suggestion(sid, status=PENDING, class_id="1", score=0.5, run=None):
    return Suggestion(suggestion_id=sid, class_id=class_id, bbox=(0.5, 0.5, 0.2, 0.2),
                      score=score, phrase="person", attributes={}, status=status, run=run)


def _set_channel(channel, run, *suggestions):
    """update() callback that replaces *channel* with *suggestions* of *run*."""
    def apply(image: ImageSuggestions) -> None:
        image.channels[channel] = ChannelSuggestions(run, list(suggestions),
                                                     next_id=len(suggestions) + 1)
    return apply


def _append(channel, run="r1"):
    """update() callback that adds one pending suggestion to *channel*."""
    def apply(image: ImageSuggestions) -> None:
        ch = image.channels.setdefault(channel, ChannelSuggestions(run))
        ch.suggestions.append(_suggestion(ch.next_id))
        ch.next_id += 1
    return apply


def _run(started="2026-12-02T01:10:00+01:00", key="gdino-base", sha="3f9a2c" * 10, finished=None):
    return SuggestionRun(
        run_id="", started=started, finished=finished, app_version="0.12.0", by="arvc@pc",
        origin="cli", channel="visible",
        model={"key": key, "id": "IDEA-Research/grounding-dino-base"},
        config={"file": "labels.yaml", "schema_version": "2.0.0", "sha256": sha},
        thresholds={"default": 0.35, "classes": {}}, scope="missing")


@pytest.fixture
def store(tmp_path):
    return SuggestionStore(tmp_path / "ds")


def test_both_channels_share_one_file_without_channel_folders(store, tmp_path):
    store.update("sub/0001", _set_channel("visible", "r1", _suggestion(1)))
    store.update("sub/0001", _set_channel("lwir", "r2", _suggestion(1, score=0.9)))

    suggestions_dir = tmp_path / "ds" / "labels" / "suggestions"
    path = suggestions_dir / "sub" / "0001.yaml"
    assert store.path_for("sub/0001") == path
    assert set(yaml.safe_load(path.read_text())) == {"visible", "lwir"}
    assert sorted(p.relative_to(suggestions_dir).as_posix() for p in suggestions_dir.rglob("*")) \
        == ["sub", "sub/0001.yaml"]
    assert store.bases() == ["sub/0001"]

    loaded = SuggestionStore(tmp_path / "ds").load("sub/0001")
    assert loaded.channels["visible"].run == "r1"
    assert loaded.channels["lwir"].suggestions[0].score == pytest.approx(0.9)


@pytest.mark.parametrize("base", ["", "/abs/0001", "../0001", "visible/0001", "sub/lwir/0001"])
def test_a_base_never_names_a_channel_folder_or_leaves_the_folder(store, base):
    with pytest.raises(ValueError):
        store.path_for(base)


def test_a_base_is_checked_once_and_its_path_kept(store, monkeypatch):
    """path_for runs for every image shown (the overlay signature) and every read: a base is
    parsed and checked the first time only; an invalid one is refused every time."""
    from backend.services.labels import suggestion_store as module
    parsed = []
    real = module.PurePosixPath
    monkeypatch.setattr(module, "PurePosixPath", lambda base: parsed.append(base) or real(base))

    paths = [store.path_for("sub/0001") for _ in range(3)]

    assert paths[0] == store._suggestions_dir / "sub" / "0001.yaml"
    assert all(path is paths[0] for path in paths)
    assert parsed == ["sub/0001"]
    for _ in range(2):
        with pytest.raises(ValueError):
            store.path_for("visible/0001")


def test_threads_updating_different_channels_of_one_image_both_survive(tmp_path, monkeypatch):
    # Widen the read-modify-write window: without the per-file lock updates would be lost.
    real_save = yaml_utils.save_yaml

    def slow_save(*args, **kwargs):
        time.sleep(0.002)
        return real_save(*args, **kwargs)
    monkeypatch.setattr(store_module, "save_yaml", slow_save)

    def worker(channel):
        own_store = SuggestionStore(tmp_path / "ds")  # the lock is shared by every store
        for _ in range(20):
            own_store.update("0001", _append(channel))

    threads = [threading.Thread(target=worker, args=(ch,)) for ch in ("visible", "lwir")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    image = SuggestionStore(tmp_path / "ds").load("0001")
    assert [len(image.channels[ch].suggestions) for ch in ("visible", "lwir")] == [20, 20]


# Updates one channel N times, each under the dataset lock, as a CLI and the GUI would.
_PROCESS_SCRIPT = """
import sys, time
from pathlib import Path
from backend.services import dataset_lock
from backend.services.labels.label_types import ChannelSuggestions, Suggestion, SuggestionStatus
from backend.services.labels.suggestion_store import SuggestionStore
dataset, channel, count = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
dataset_lock.set_process_holder("cli", "test_" + channel)
store = SuggestionStore(dataset)
def add(image):
    ch = image.channels.setdefault(channel, ChannelSuggestions("r1"))
    ch.suggestions.append(Suggestion(ch.next_id, "1", (0.5, 0.5, 0.2, 0.2), 0.5, None, {},
                                     SuggestionStatus.PENDING))
    ch.next_id += 1
for _ in range(count):
    deadline = time.monotonic() + 30
    while True:
        try:
            locks = dataset_lock.acquire([dataset])
            break
        except dataset_lock.DatasetInUseError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.005)
    with locks:
        store.update("0001", add)
"""


def test_processes_updating_different_channels_under_the_dataset_lock_both_persist(tmp_path):
    dataset = tmp_path / "ds"
    dataset.mkdir()
    procs = [subprocess.Popen([sys.executable, "-c", _PROCESS_SCRIPT, str(dataset), channel, "10"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=_env())
             for channel in ("visible", "lwir")]
    for proc in procs:
        _out, err = proc.communicate(timeout=60)
        assert proc.returncode == 0, err

    image = SuggestionStore(dataset).load("0001")
    assert [len(image.channels[ch].suggestions) for ch in ("visible", "lwir")] == [10, 10]


def test_a_rewrite_within_one_mtime_tick_is_seen(tmp_path, monkeypatch):
    real_stat = os.stat

    class _SameTick:
        """os.stat result whose mtime never changes, as on a coarse-timestamp filesystem."""

        def __init__(self, result):
            self._result = result

        def __getattr__(self, name):
            return getattr(self._result, name)

        st_mtime_ns = 1_000_000_000
        st_mtime = 1.0

    monkeypatch.setattr(os, "stat", lambda *args, **kwargs: _SameTick(real_stat(*args, **kwargs)))
    reader = SuggestionStore(tmp_path / "ds")
    writer = SuggestionStore(tmp_path / "ds")

    writer.update("0001", _set_channel("visible", "r1", _suggestion(1, score=0.5)))
    assert reader.load("0001").channels["visible"].suggestions[0].score == pytest.approx(0.5)
    # Same size, same (patched) mtime: only the inode tells the files apart.
    writer.update("0001", _set_channel("visible", "r1", _suggestion(1, score=0.6)))
    assert reader.load("0001").channels["visible"].suggestions[0].score == pytest.approx(0.6)


def test_the_file_is_removed_when_empty(store):
    store.update("0001", _set_channel("visible", "r1", _suggestion(1)))
    path = store.path_for("0001")
    assert path.exists()

    image = store.update("0001", lambda im: im.channels["visible"].suggestions.clear())
    assert image.is_empty()
    assert not path.exists()
    assert store.bases() == []
    assert store.load("0001").channels == {}


def test_an_unreadable_file_raises_and_is_never_overwritten(store):
    path = store.path_for("0001")
    path.parent.mkdir(parents=True)
    path.write_text("visible: {run: r1, suggestions: [{id: 1, status: bogus}]}\n")

    with pytest.raises(SuggestionFileError):
        store.load("0001")
    with pytest.raises(SuggestionFileError):
        store.update("0001", _append("lwir"))
    assert "bogus" in path.read_text()


def test_clear_without_keep_removes_everything(store):
    store.update("a", _set_channel("visible", "r2", _suggestion(1), _suggestion(2, REJECTED)))
    store.update("b", _set_channel("lwir", "r2", _suggestion(1)))

    assert store.clear() == 3
    assert store.bases() == []


def test_clear_keeps_what_keep_names_carried_with_its_own_run(store):
    store.update("a", _set_channel("visible", "r2", _suggestion(1), _suggestion(2, REJECTED),
                                   _suggestion(3, REJECTED, run="r1")))
    store.update("a", _set_channel("lwir", "r2", _suggestion(1)))
    store.update("b", _set_channel("visible", "r2", _suggestion(1)))
    seen = []

    def keep(base, channel, suggestions):
        seen.append((base, channel, [s.suggestion_id for s in suggestions]))
        return [s for s in suggestions if s.status == REJECTED]

    assert store.clear(keep=keep) == 3
    assert sorted(seen) == [("a", "lwir", [1]), ("a", "visible", [1, 2, 3]), ("b", "visible", [1])]
    assert store.bases() == ["a"]
    image = store.load("a")
    assert list(image.channels) == ["visible"]
    # The kept suggestions cite their own run; the channel has none, so it counts as not detected
    assert image.channels["visible"].run is None
    assert [(s.suggestion_id, s.run) for s in image.channels["visible"].suggestions] \
        == [(2, "r2"), (3, "r1")]


def test_clear_of_given_bases_leaves_the_others(store):
    store.update("a", _set_channel("visible", "r1", _suggestion(1)))
    store.update("b", _set_channel("visible", "r1", _suggestion(1)))
    assert store.clear(["a", "missing"]) == 1
    assert store.bases() == ["b"]


def test_runs_survive_clear(store, tmp_path):
    run_id = store.begin_run(_run())
    store.update("a", _set_channel("visible", run_id, _suggestion(1)))
    runs_file = tmp_path / "ds" / "labels" / "autolabel_runs.yaml"
    before = runs_file.read_bytes()

    store.clear()

    assert runs_file.read_bytes() == before
    assert list(store.runs()) == [run_id]


def test_begin_and_finish_run(store, tmp_path):
    run = _run()
    run_id = store.begin_run(run)
    assert run_id == "20261202-0110-gdino-base-3f9a2c" == run.run_id
    store.finish_run(run_id, finished="2026-12-02T02:00:00+01:00", images=12, errors=1)

    stored = SuggestionStore(tmp_path / "ds").runs()[run_id]
    assert (stored.finished, stored.images, stored.errors, stored.cancelled) \
        == ("2026-12-02T02:00:00+01:00", 12, 1, False)
    with pytest.raises(KeyError):
        store.finish_run("nope", images=1)
    with pytest.raises(TypeError):
        store.finish_run(run_id, colour="red")


def test_run_id_collision_gets_a_suffix(store):
    ids = [store.begin_run(_run()) for _ in range(3)]
    assert ids == ["20261202-0110-gdino-base-3f9a2c", "20261202-0110-gdino-base-3f9a2c-2",
                   "20261202-0110-gdino-base-3f9a2c-3"]
    assert store.begin_run(_run(sha="abcdef" * 10)) == "20261202-0110-gdino-base-abcdef"
    assert list(store.runs()) == ids + ["20261202-0110-gdino-base-abcdef"]


def test_begin_run_needs_model_key_and_schema_hash(store):
    with pytest.raises(ValueError):
        store.begin_run(_run(key=None))
    with pytest.raises(ValueError):
        store.begin_run(_run(sha=None))


def test_prune_keeps_cited_runs(store):
    finished = "2026-12-02T02:00:00+01:00"
    by_label, by_channel, by_rejection, unused = (store.begin_run(_run(finished=finished))
                                                  for _ in range(4))
    running = store.begin_run(_run())
    store.update("a", _set_channel("visible", by_channel, _suggestion(1),
                                   _suggestion(2, REJECTED, run=by_rejection)))

    assert store.prune_runs({by_label}) == 1
    assert set(store.runs()) == {by_label, by_channel, by_rejection, running}
    assert unused not in store.runs()
    assert store.prune_runs({by_label}) == 0


def test_prune_keeps_a_run_that_begins_and_finishes_during_its_listing(tmp_path, monkeypatch):
    """A GUI prune whose listing overlaps a whole short batch run (another store on the
    same dataset): the run's file was written after the listing, so the prune must not
    take that run for an uncited one."""
    gui, worker = SuggestionStore(tmp_path / "ds"), SuggestionStore(tmp_path / "ds")
    old = worker.begin_run(_run(finished="2026-12-02T01:11:00+01:00"))
    worker.update("a", _set_channel("visible", old, _suggestion(1)))
    batch = []
    real_load = SuggestionStore.load

    def load_then_run_a_batch(self, base):
        loaded = real_load(self, base)
        if self is gui and not batch:
            batch.append(worker.begin_run(_run()))
            worker.update("z", _set_channel("visible", batch[0], _suggestion(1)))
            worker.finish_run(batch[0], finished="2026-12-02T01:12:00+01:00", images=1)
        return loaded

    monkeypatch.setattr(SuggestionStore, "load", load_then_run_a_batch)
    assert gui.prune_runs(set()) == 0
    assert set(SuggestionStore(tmp_path / "ds").runs()) == {old, batch[0]}
    monkeypatch.undo()
    assert gui.prune_runs(set()) == 0  # cited by z, now that the listing sees it


def test_review_counts_ignore_trashed_images(store):
    store.update("kept", _set_channel("visible", "r1", _suggestion(1), _suggestion(2, REJECTED),
                                      _suggestion(3, class_id="2")))
    store.update("kept", _set_channel("lwir", "r1", _suggestion(1)))
    store.update("trashed", _set_channel("visible", "r1", _suggestion(1), _suggestion(2)))

    assert store.review_counts(["kept", "no_suggestions"], {}) == {
        "1": {"pending": 2, "rejected": 1},
        "2": {"pending": 1},
    }


def test_review_counts_count_a_suggestion_saved_with_another_class_as_reclassified(store):
    """Accepted or edited, then its label got another class: wrong for the suggested class."""
    accepted, edited, kept = (_suggestion(sid, status) for sid, status in (
        (1, SuggestionStatus.ACCEPTED), (2, SuggestionStatus.EDITED), (3, SuggestionStatus.EDITED)))
    accepted.label_id, edited.label_id, kept.label_id = 10, 11, 12
    store.update("a", _set_channel("visible", "r1", accepted, edited, kept))
    store.update("a", _set_channel("lwir", "r1", _suggestion(1, SuggestionStatus.ACCEPTED)))

    # Labels 10 and 11 were given class 3; label 12 kept the suggested class. The lwir
    # channel has no labels listed (unreadable or none), so its suggestion keeps its status.
    label_classes = {("a", "visible"): {10: "3", 11: "3", 12: "1"}}
    assert store.review_counts(["a"], label_classes) == {
        "1": {"reclassified": 2, "edited": 1, "accepted": 1},
    }
