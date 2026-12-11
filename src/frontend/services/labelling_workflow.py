"""Labelling workflow controller: the GUI side of labelling a dataset or collection.

Owns the manual and auto labelling modes, the label context menu, the new-box and edit
flows, attribute propagation, detection runs, the detection model and label schema
configuration, clearing suggestions, the labeller name, the covered-suggestions debug view,
the outdated-suggestions warning and the label reports. ImageViewer only wires its actions
and views here.

"Run labelling on dataset…" runs the shared autolabel runner (autolabel_runner) in the
background (AutolabelRunnable) with the loaded detector and attribute model; "Suggest
attributes for labels…" runs its attributes-only loop the same way. The models are not
thread-safe, so nothing else detects with them or reconfigures them while a run lasts:
auto mode waits, "Label current" and the model and schema configuration say so, and a
dataset switch or the app's close stops the run first.

Before a model loads without a usable CUDA GPU, the person is told why (no NVIDIA GPU, or
one CUDA cannot use: common.compute_device) and decides whether to go on on the CPU.
"""

from __future__ import annotations

import os
import threading
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, Optional, Tuple, TypeVar, Union

from PyQt6.QtCore import QObject, QRunnable, QThreadPool, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (QApplication, QCheckBox, QFileDialog, QInputDialog, QMenu,
                             QMessageBox, QWidget)

from backend.dataset_layout import discover_workspace
from backend.services.collection import Collection, open_datasets
from backend.services.dataset_lock import LockRefusal
from backend.services.image_source import ImageSource
from backend.services.labels.attribute_propagator import propagate_to_neighbours
from backend.services.labels.autolabel_runner import (AttributeReport, AttributeRequest, AutolabelReport,
                                                      AutolabelRequest, plan_autolabel, plan_label_attributes,
                                                      run_autolabel, run_label_attributes)
from backend.services.labels.detection.attribute_model import (DEFAULT_ATTRIBUTE_MODEL, AttributeModel,
                                                               attribute_model_spec, create_attribute_model)
from backend.services.labels.label_service import SuggestionGoneError
from backend.services.labels.label_storage import LabelFileError
from backend.services.labels.label_summary_derivation import summarize_datasets
from backend.services.labels.label_types import (LABEL_CHANNELS, LabelConfig, SuggestionStatus,
                                                 install_workspace_labels_config, resolve_labels_config)
from backend.services.labels.suggestion_store import SuggestionFileError
from backend.services.progress_reporter import ProgressReporter
from common import compute_device
from common.cancel_controller import CancelController
from common.log_utils import log_debug, log_error, log_info, log_warning
from common.provenance import ORIGIN_GUI, default_author, labeller, set_labeller
from common.ui_messages import (dataset_display_name, with_skipped_datasets,
                                workspace_schema_not_copied_message)
from config import get_config
from frontend.utils.ui_guards import require_dataset, require_images
from frontend.widgets.autolabel_dialog import AutolabelDialog
from frontend.widgets.label_model_dialog import LabelModelDialog, describe_suggested_attributes
from frontend.widgets.label_report_dialog import LabelReportDialog

if TYPE_CHECKING:
    from backend.services.dataset_session import DatasetSession
    from backend.services.labels import LabelService
    from backend.services.labels.label_service import LabelRef, SuggestResult
    from backend.services.overlay_orchestrator import OverlayOrchestrator
    from backend.services.progress_tracker import ProgressTracker
    from backend.services.view_state_controller import ViewStateController
    from frontend.widgets.zoom_pan import ZoomPanView

config = get_config()

_T = TypeVar("_T")

# Overlay warning on a channel whose suggestions came from another model (the detector or
# the attribute model) or schema
OUTDATED_SUGGESTIONS_NOTICE = "Outdated suggestions: other model or schema"


@dataclass
class _SessionRun:
    """The autolabel run of one channel that auto mode detects under, until it is ended."""
    run_id: str
    images: int = 0
    errors: int = 0


class _AutolabelSignals(QObject):
    progress = pyqtSignal(int, int, str)  # steps done, steps in the run, the image just done ('' else)
    imageDone = pyqtSignal(str)  # an image's suggestions or labels were written (or it failed)
    finished = pyqtSignal(object)  # always: the job's report, None when the run stopped with an error
    failed = pyqtSignal(str)  # the error that stopped the run (emitted just before finished)


class _SignalReporter(ProgressReporter):
    """The runner's progress as the runnable's signals. The runner's step of an image names
    it as the viewer does, so that step also emits imageDone."""

    def __init__(self, signals: _AutolabelSignals, cancel_check: Callable[[], bool]) -> None:
        super().__init__(use_tqdm=False, cancel_check=cancel_check, on_progress=signals.progress.emit)
        self._signals = signals

    def advance(self, n: int = 1, suffix: str = "") -> None:
        super().advance(n, suffix)
        if suffix:
            self._signals.imageDone.emit(suffix)


class AutolabelRunnable(QRunnable):
    """One batch job of the GUI's loaded models on a worker thread: an autolabel run
    (run_autolabel) or an attributes-only run (run_label_attributes), as *job*, which gets
    the progress reporter and returns the runner's report.

    The job takes the lock of each target dataset as it reaches it; the viewer already holds
    its open dataset, so that is a no-op. cancel() stops it before its next image; finished
    is always emitted, after failed when the job stopped with an error.
    """

    def __init__(
        self,
        job: Callable[[ProgressReporter], Union[AutolabelReport, AttributeReport]],
        channel: str,
        dataset_path: Path,
    ) -> None:
        super().__init__()
        # Python owns it: the workflow keeps it until its finished is handled, and a
        # QThreadPool.tryTake (_stop_batch) on a run that already returned must not touch a
        # deleted C++ object
        self.setAutoDelete(False)
        self.job = job
        self.channel = channel
        self.dataset_path = dataset_path  # the dataset or collection open when it started
        self.signals = _AutolabelSignals()
        self._cancel = threading.Event()
        self._done = threading.Event()

    def cancel(self) -> None:
        """Stop before the next image (the image being detected is finished and stored)."""
        self._cancel.set()

    def wait(self) -> None:
        """Block until the runner has returned (the detector is free again)."""
        self._done.wait()

    def drop_unstarted(self) -> None:
        """The pool gave the run back before it started (QThreadPool.tryTake): nothing holds
        the detector. finished(None) is delivered by the event loop, as after a run."""
        self._done.set()
        QTimer.singleShot(0, lambda: self._emit(self.signals.finished, None))

    def run(self) -> None:
        report: Optional[Union[AutolabelReport, AttributeReport]] = None
        try:
            report = self.job(_SignalReporter(self.signals, self._cancel.is_set))
        except Exception as exc:  # noqa: BLE001 - shown in the GUI; the runner catches per-image errors
            log_error(f"Labelling of {self.dataset_path} failed:\n{traceback.format_exc()}", "LABELS")
            self._emit(self.signals.failed, str(exc))
        finally:
            self._done.set()
            self._emit(self.signals.finished, report)

    @staticmethod
    def _emit(signal: Any, value: Any) -> None:
        try:
            signal.emit(value)
        except RuntimeError:
            pass  # the receiver is gone (the app is closing)


class LabellingWorkflow(QObject):
    """Manages GUI labelling: modes, box flows, detection runs, configuration and reports."""

    statusMessage = pyqtSignal(str, int)

    def __init__(
        self,
        session: DatasetSession,
        label_service: LabelService,
        ui: Any,
        lwir_view: ZoomPanView,
        vis_view: ZoomPanView,
        view_state: ViewStateController,
        overlay_orchestrator: OverlayOrchestrator,
        progress_tracker: ProgressTracker,
        cancel_controller: CancelController,
        thread_pool: QThreadPool,
        parent: QWidget,
        # Callbacks
        invalidate_overlay_cache: Callable[..., None],
        load_current: Callable[[], None],
        load_image_pair: Callable[[str], None],
        get_current_base: Callable[[], Optional[str]],
        get_workspace_dir: Callable[[], Optional[str]],
        get_workspace_root: Callable[[], str],
        persist_preferences: Callable[..., None],
        sync_action_states: Callable[[], None],
        on_cancel_state: Callable[[], None],
    ):
        super().__init__(parent)
        self.session = session
        self.label_service = label_service
        self.ui = ui
        self.lwir_view = lwir_view
        self.vis_view = vis_view
        self.view_state = view_state
        self.overlay_orchestrator = overlay_orchestrator
        self.progress_tracker = progress_tracker
        self._cancel_controller = cancel_controller
        self._thread_pool = thread_pool
        self._window = parent  # parent of the dialogs and menus

        self._invalidate_overlay_cache = invalidate_overlay_cache
        self._load_current = load_current
        self._load_image_pair = load_image_pair
        self._get_current_base = get_current_base
        self._get_workspace_dir = get_workspace_dir
        self._get_workspace_root = get_workspace_root
        self._persist_preferences = persist_preferences
        self._sync_action_states = sync_action_states
        self._on_cancel_state = on_cancel_state  # the cancel button follows the cancel controller

        preferences = session.cache_service.get_preferences()
        self.label_model_path = preferences.get("label_model")
        # Suggest attributes with the boxes (the attribute model): on by default, as recommended
        self.label_attributes_enabled = bool(preferences.get("label_attributes", True))
        # The person agreed to run the models on the CPU this session (_confirm_compute_device)
        self._cpu_accepted = False
        # A saved schema path that no longer exists (for example, the default schema before it was
        # renamed) falls back to the default one.
        saved_label_yaml = preferences.get("label_yaml")
        if saved_label_yaml and not Path(saved_label_yaml).exists():
            saved_label_yaml = None
        default_schema = config.default_labels_schema_path
        self.label_yaml_path = saved_label_yaml or (str(default_schema) if default_schema.exists() else None)
        self.label_input_mode = preferences.get("label_input_mode", "visible")
        # Inter-frame attribute propagation: on by default
        self.attr_propagation_enabled = bool(preferences.get("label_propagate_attrs", True))
        # Who labels (provenance 'by'); empty records user@host
        self.labeller_name = str(preferences.get("labeller_name") or "").strip()
        set_labeller(self.labeller_name)
        # Debug view of the suggestions a label of the same class covers: off by default
        self.label_service.show_covered = bool(preferences.get("show_covered_suggestions", False))

        self.manual_label_mode = False
        self.auto_label_active = False
        self._auto_detected_bases: set[tuple[str, str]] = set()  # (base, channel) already processed
        # Auto mode's run per channel; ended when auto mode, the dataset, the model or the schema change
        self._session_runs: dict[str, _SessionRun] = {}
        # One of the GUI's own runs ended since the last prune (_prune_runs)
        self._runs_to_prune = False
        # "Run labelling on dataset…" in the background, until its finished is handled
        self._batch: Optional[AutolabelRunnable] = None
        self._detections_running = 0  # single-image detections (detect current, auto mode)
        self._shut_down = False  # the window is closing: a late finished does not redraw

    @property
    def busy(self) -> bool:
        """True while a detection runs on the open dataset (a single-image one processes events
        meanwhile; "Run labelling on dataset…" runs in the background), so the viewer must not
        switch datasets under it by itself."""
        return self._batch is not None or self._detections_running > 0

    def _waits_for_batch(self, what: str) -> bool:
        """True, said in the status bar, while "Run labelling on dataset…" runs: *what* would
        use or reconfigure the detector the run is using."""
        if self._batch is None:
            return False
        self.statusMessage.emit(f"{what} waits until the labelling of the dataset ends "
                                "(the cancel button stops it).", 4000)
        return True

    @contextmanager
    def _detecting(self) -> Iterator[None]:
        self._detections_running += 1
        try:
            yield
        finally:
            self._detections_running -= 1

    def open(self, dir_path: Path, source: ImageSource) -> None:
        """Label this dataset or collection; a collection stores its labels per child dataset.

        The schema and the detector are kept across datasets. The previous dataset's runs
        were ended before the session switched datasets (end_session_runs).
        """
        is_collection = isinstance(source, Collection)
        self._stop_batch()  # the new dataset's schema reconfigures the detector
        self.label_service.open(dir_path, source)
        self._auto_detected_bases.clear()
        config_path = resolve_labels_config(dir_path, self._preferred_label_yaml())
        if config_path:
            if self._load_label_config(config_path):
                if is_collection:
                    log_debug(f"Loaded label config for collection: {config_path}", "VIEWER")
                self._on_class_map_updated()
        elif not is_collection:
            self.label_yaml_path = None

    def leave_manual_mode(self) -> None:
        """Turn manual mode off without its action (the caller syncs the actions)."""
        self.manual_label_mode = False
        self.update_labeling_views()

    def close(self) -> None:
        """Stop labelling the open dataset or collection (its runs are stopped and ended)."""
        self._stop_batch()
        self.end_session_runs()
        self.label_service.close()

    def shutdown(self) -> None:
        """Unload the detector. Label changes are already on disk. Auto mode ends with it, so a
        late navigation does not ask for a detector again."""
        self.auto_label_active = False
        self._shut_down = True
        self._stop_batch()
        self.end_session_runs()
        self.label_service.unload_detector()

    def end_session_runs(self) -> None:
        """End auto mode's runs (a run records one dataset, model and schema), then prune the
        runs nothing cites any more, as a batch run does (_prune_runs). A run whose end
        cannot be recorded is logged and stays open in the registry.

        Both write the open dataset's run registry, so the viewer calls this before the
        session switches or unloads datasets, which releases the dataset's lock. The
        dataset stays open for labelling: if the switch is cancelled, auto mode goes on
        under a new run."""
        for run in self._session_runs.values():
            try:
                self.label_service.end_run(run.run_id, images=run.images, errors=run.errors, cancelled=False)
            except (OSError, SuggestionFileError) as exc:
                log_error(f"Could not record the end of autolabel run {run.run_id}: {exc}", "LABELS")
            self._runs_to_prune = True
        self._session_runs.clear()
        self._prune_runs()

    def _prune_runs(self) -> None:
        """LabelService.prune_runs once some of the GUI's own runs ended: when auto mode's
        runs end (auto mode off, another dataset, model or schema), not after every
        "Label current", since it reads every label and suggestion file of the dataset.

        A "Label current" defers its prune to the next of those, so it may run when the
        viewer switches datasets (end_session_runs), on the UI thread, while the dataset is
        still open and locked: that read adds to the switch on a slow disk. It stays on this
        thread: it walks the label service's open datasets, which open replaces right after.

        Not while "Run labelling on dataset…" runs: it prunes at its own end (the store
        keeps a run that finishes during the listing anyway). A registry that cannot be
        written is logged (pruning is housekeeping: the next prune tries again)."""
        if not self._runs_to_prune or self._batch is not None:
            return
        try:
            self.label_service.prune_runs()
        except OSError as exc:
            log_error(f"Could not prune the autolabel runs: {exc}", "LABELS")
            return
        self._runs_to_prune = False

    def _suggest_in_session_run(self, base: str, channel: str) -> SuggestResult:
        """Detect on *base* under auto mode's run of *channel* (begun on first use)."""
        run = self._session_runs.get(channel)
        if run is None:
            run_id = self.label_service.begin_run(origin=ORIGIN_GUI, channel=channel, scope="missing")
            run = self._session_runs[channel] = _SessionRun(run_id)
        try:
            result = self.label_service.suggest(base, channel, run_id=run.run_id)
        except Exception:
            run.errors += 1
            raise
        run.images += 1
        return result

    def _preferred_label_yaml(self) -> Optional[Path]:
        """The label schema the user chose (resolve_labels_config skips it if missing)."""
        return Path(self.label_yaml_path) if self.label_yaml_path else None

    def _load_label_config(self, path: Path) -> bool:
        """Load the label schema at *path*; False, logged and shown, when it is rejected.

        A rejected schema changes nothing (LabelService.load_config is atomic): the
        previous schema and detector are kept.
        """
        self.end_session_runs()  # a run records the schema it detects with
        try:
            self.label_service.load_config(path)
        except ValueError as exc:
            log_error(f"Label schema rejected: {exc}", "LABELS")
            kept = ("Labelling keeps using the previous schema." if self.label_service.config
                    else "Labelling has no schema until a valid one is configured.")
            QMessageBox.warning(
                self._window, "Label schema",
                f"This label schema cannot be used.\n\n{exc}\n\n{kept}",
            )
            return False
        return True

    # ------------------------------------------------------------------
    # Model and schema configuration
    # ------------------------------------------------------------------

    def handle_configure_label_model(self) -> None:
        """Let the user pick a detection model from the factory registry and whether the
        attribute model suggests attribute values with the boxes (LabelModelDialog)."""
        from backend.services.labels.detection.detector_factory import (
            list_available_models,
        )

        if self._waits_for_batch("Changing the detection model"):
            return
        specs = list_available_models()
        choice = LabelModelDialog.ask(
            self._window, specs, self._saved_model_key(), self.label_attributes_enabled,
            attribute_model_spec(DEFAULT_ATTRIBUTE_MODEL), describe_suggested_attributes(self.label_service.config),
        )
        if choice is None:
            return
        spec, attributes = choice

        # If the model needs a weights file, ask for it
        file_path: str | None = None
        if spec.needs_file:
            path, _ = QFileDialog.getOpenFileName(
                self._window, "Select model weights", self._get_workspace_root(),
                "Model (*.pt *.pth)",
            )
            if not path:
                return
            file_path = path

        # Models that need the label schema need it loaded
        if spec.needs_config and not self.label_service.config:
            QMessageBox.information(
                self._window, "Detection Model",
                "This model requires a label schema.\n\n"
                "Configure a labels YAML first.",
            )
            return

        if not self._confirm_compute_device():
            return
        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            self.end_session_runs()  # a run records the models it labels with
            self.label_service.load_detector(spec.key, file_path=file_path)
            self.label_attributes_enabled = attributes
            self.label_service.set_attribute_model(self._attribute_model_choice())
            self.label_model_path = file_path or spec.key
            self._persist_preferences(label_model=self.label_model_path, label_attributes=attributes)
            self.statusMessage.emit(f"Model loaded: {self._models_text(spec.display_name)}", 3000)
        except Exception as e:
            QMessageBox.warning(
                self._window, "Model Error", f"Failed to load model:\n{e}",
            )
            return
        finally:
            QApplication.restoreOverrideCursor()
        # Redraw only (no auto-mode detection: this may run inside one): the
        # outdated-suggestions warning compares with the model
        base = self._get_current_base()
        if base:
            self._load_image_pair(base)

    def handle_configure_label_yaml(self) -> None:
        if self._waits_for_batch("Changing the label schema"):
            return
        path, _ = QFileDialog.getOpenFileName(self._window, "Select labels YAML", self._get_workspace_root(), "YAML (*.yaml *.yml)")
        if not path:
            return
        # The workspace copy is the single authoritative schema: ask before replacing it
        # (no question when the user picked that copy itself).
        if self._get_workspace_dir():
            ws_config = Path(self._get_workspace_dir()) / config.labels_config_filename
            if ws_config.exists() and not os.path.samefile(path, ws_config):
                reply = QMessageBox.question(
                    self._window, "Configure labels YAML",
                    f"The workspace already has a label config:\n{ws_config}\n\n"
                    f"Replace it with:\n{path}?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    return
        # A rejected schema is neither remembered nor copied into the workspace.
        if not self._load_label_config(Path(path)):
            return
        self.label_yaml_path = path
        self._persist_preferences(label_yaml=path)
        copied = self._install_workspace_schema(Path(path), "Configure labels YAML")
        self._on_class_map_updated()
        if copied:
            self.statusMessage.emit("Label classes loaded and saved to workspace.", 3000)

    def handle_reload_label_config(self) -> None:
        """Reload label config from source, updating workspace copy."""
        if self._waits_for_batch("Reloading the label schema"):
            return
        if not self.label_yaml_path:
            QMessageBox.information(
                self._window, "Reload Config",
                "No source label config configured.\n\n"
                "Use 'Configure labels YAML…' first to set a source config."
            )
            return

        source_path = Path(self.label_yaml_path)
        if not source_path.exists():
            QMessageBox.warning(
                self._window, "Reload Config",
                f"Source config not found:\n{source_path}\n\n"
                "Use 'Configure labels YAML…' to select a new source."
            )
            return

        # Confirm overwrite of workspace config
        if self._get_workspace_dir() and (Path(self._get_workspace_dir()) / config.labels_config_filename).exists():
            reply = QMessageBox.question(
                self._window, "Reload Config",
                f"This will reload the workspace label config from:\n{source_path}\n\n"
                "Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        # Force reload and copy to workspace (a rejected schema is not copied)
        if not self._load_label_config(source_path):
            return
        copied = self._install_workspace_schema(source_path, "Reload Config")
        self._on_class_map_updated()
        if copied:
            self.statusMessage.emit("Label config reloaded from source.", 3000)

    def _install_workspace_schema(self, source: Path, title: str) -> bool:
        """Make ``source`` the workspace's label schema (install_workspace_labels_config);
        False, said in a message, when the workspace copy could not be replaced. True as well
        when there is no workspace (nothing to copy)."""
        workspace_dir = self._get_workspace_dir()
        if not workspace_dir:
            return True
        if install_workspace_labels_config(source, Path(workspace_dir)) is not None:
            return True
        QMessageBox.warning(self._window, title, workspace_schema_not_copied_message(
            Path(workspace_dir) / config.labels_config_filename))
        return False

    # ------------------------------------------------------------------
    # Detection, modes and box flows
    # ------------------------------------------------------------------

    def _require_detector(self) -> bool:
        """A schema, an open dataset and a detector are ready for detection.

        Without a detector, the saved model (preference 'label_model') is loaded; the
        model picker opens only when that fails or none is saved.
        """
        if not self.label_service.is_ready:
            QMessageBox.information(self._window, "Labelling", "Configure a labels YAML first.")
            return False
        if self.label_service.has_detector:
            return True
        if not self._confirm_compute_device():
            return False
        if self.label_model_path and self._load_saved_detector(self.label_model_path):
            return True
        self.handle_configure_label_model()
        return self.label_service.has_detector

    def _confirm_compute_device(self) -> bool:
        """True when the models may load: CUDA is usable, or the person agreed (once per
        session) to run them on the CPU after being told why CUDA cannot be used
        (compute_device: no NVIDIA GPU, or one CUDA cannot use, with the reason)."""
        if self._cpu_accepted:
            return True
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            check = compute_device.check_compute_device()
        except ImportError:
            return True  # loading the model reports that torch is missing
        finally:
            QApplication.restoreOverrideCursor()
        warning = check.warning()
        if warning is None:
            return True
        log_warning(f"Labelling models: {check.summary}", "LABELS")
        reply = QMessageBox.warning(
            self._window, "Labelling models", f"{warning}\n\nGo on with the models on the CPU?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            self.statusMessage.emit("Labelling models not loaded: no usable GPU.", 4000)
            return False
        self._cpu_accepted = True
        return True

    def _saved_model_key(self) -> Optional[str]:
        """Registry key of the saved model: the key itself, or the model that takes the saved
        weights file; None when nothing is saved."""
        from backend.services.labels.detection.detector_factory import (
            list_available_models,
        )

        if not self.label_model_path:
            return None
        specs = list_available_models()
        if any(spec.key == self.label_model_path for spec in specs):
            return self.label_model_path
        return next((spec.key for spec in specs if spec.needs_file), None)

    def _attribute_model_choice(self) -> Optional[AttributeModel]:
        """A new attribute model when attributes are on (not loaded: runs load it when the
        schema suggests attributes on their channel), else None."""
        return create_attribute_model(DEFAULT_ATTRIBUTE_MODEL) if self.label_attributes_enabled else None

    def _models_text(self, detector_name: str) -> str:
        """The models labelling uses, for messages: the detector, and the attribute model when on."""
        attribute_model = self.label_service.attribute_model
        return detector_name + (f" + attributes ({attribute_model.spec.display_name})" if attribute_model else "")

    def _load_saved_detector(self, saved: str) -> bool:
        """Load the model saved by the picker (a registry key, or the weights file of the
        model that takes one) with the attribute model when attributes are on. False
        (logged) when it cannot be loaded."""
        from backend.services.labels.detection.detector_factory import (
            list_available_models,
        )

        specs = list_available_models()
        spec = next((s for s in specs if s.key == saved), None)
        file_path: str | None = None
        if spec is None:
            if not Path(saved).is_file():
                log_warning(f"Saved detection model {saved!r} is neither a model nor a weights file", "LABELS")
                return False
            spec = next(s for s in specs if s.needs_file)
            file_path = saved
        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            self.end_session_runs()  # a run records the models it labels with
            self.label_service.load_detector(spec.key, file_path=file_path)
            self.label_service.set_attribute_model(self._attribute_model_choice())
        except Exception as exc:
            log_warning(f"Saved detection model {saved!r} could not be loaded: {exc}", "LABELS")
            return False
        finally:
            QApplication.restoreOverrideCursor()
        self.statusMessage.emit(f"Model loaded: {self._models_text(spec.display_name)}", 3000)
        return True

    def _label_channel(self) -> str:
        return "lwir" if self.label_input_mode == "lwir" else "visible"

    def _label_image_path(self, base: str) -> Optional[Path]:
        return self.session.get_image_path(base, self._label_channel())

    def handle_toggle_detection_channel(self) -> None:
        """Toggle detection input between visible and lwir."""
        if self.label_input_mode == "lwir":
            self.label_input_mode = "visible"
        else:
            self.label_input_mode = "lwir"
        self._persist_preferences(label_input_mode=self.label_input_mode)
        self.sync_detection_channel_action()
        self.statusMessage.emit(
            f"Detection channel set to: {self.label_input_mode}", 3000,
        )

    def sync_detection_channel_action(self) -> None:
        """Update menu action text to reflect current channel."""
        if hasattr(self.ui, "action_label_detection_channel"):
            ch = self.label_input_mode.upper()
            self.ui.action_label_detection_channel.setText(
                f"Detection channel: {ch}"
            )

    def update_labeling_views(self) -> None:
        self.vis_view.set_labeling_mode(self.manual_label_mode)
        self.lwir_view.set_labeling_mode(self.manual_label_mode)
        self.vis_view.set_auto_label_mode(self.auto_label_active)
        self.lwir_view.set_auto_label_mode(self.auto_label_active)

    def handle_manual_label_mode_toggle(self, enabled: bool) -> None:
        if enabled and not require_images(self._window, "Manual labels"):
            self.manual_label_mode = False
            self.update_labeling_views()
            self._sync_action_states()
            return
        if enabled and self.auto_label_active:
            self.toggle_auto_label_mode(False)
        self.manual_label_mode = enabled
        self.update_labeling_views()
        self._sync_action_states()
        if enabled:
            if not self.view_state.show_labels:
                self.view_state.show_labels = True
                self._persist_preferences(show_labels=True)
            self.statusMessage.emit(
                "Manual label mode: click two corners (rubber band), right-click to delete a box, Esc cancels.",
                5000,
            )
        else:
            self.statusMessage.emit("Manual label mode off.", 2000)

    def handle_auto_label_mode_toggle(self, enabled: bool) -> None:
        """Handle auto-labelling mode toggle from menu / context menu."""
        if enabled and not require_images(self._window, "Auto labelling"):
            self.auto_label_active = False
            self._sync_action_states()
            return
        if enabled:
            if not self._require_detector():
                self.auto_label_active = False
                self._sync_action_states()
                return
            # Deactivate manual mode if it was active (mutual exclusion)
            if self.manual_label_mode:
                self.toggle_manual_label_mode(False)
        self.auto_label_active = enabled
        self.update_labeling_views()
        self._sync_action_states()
        if enabled:
            self._auto_detected_bases.clear()
            if not self.view_state.show_labels:
                self.view_state.show_labels = True
                self._persist_preferences(show_labels=True)
            self.statusMessage.emit(
                "Auto label mode: images without suggestions are detected on navigation. "
                "Right-click a box to review it.",
                5000,
            )
            # Run detection on the current image immediately
            self.run_auto_label_on_current()
        else:
            self.end_session_runs()
            self.statusMessage.emit("Auto label mode off.", 2000)

    def _change_labels(self, base: str, what: str, change: Callable[[], _T]) -> Optional[_T]:
        """Run a label change of *base*; a label file that cannot be read or written is
        reported to the person (and logged) instead of reaching the crash handler.

        *what* names the change for the message ("add the label", "clear the labels"...).
        Returns the change's result, or None when it failed (nothing was changed on disk).
        """
        try:
            return change()
        except SuggestionGoneError as exc:
            log_debug(f"Could not {what} on {base}: {exc}", "LABELS")
            self._suggestion_gone(base)
        except SuggestionFileError as exc:
            log_error(f"Could not {what} on {base}: {exc}", "LABELS")
            QMessageBox.warning(
                self._window, "Damaged suggestion file",
                f"Could not {what} on {base}: its suggestion file is damaged and cannot be read.\n\n"
                f"{exc.path}\n\nThe file was left untouched. Fix or remove it, then try again.",
            )
        except LabelFileError as exc:
            log_error(f"Could not {what} on {base}: {exc}", "LABELS")
            QMessageBox.warning(
                self._window, "Damaged label file",
                f"Could not {what} on {base}: its label file is damaged and cannot be read.\n\n"
                f"{exc.path}\n\nThe file was left untouched. Fix or remove it, then try again.",
            )
        except OSError as exc:
            log_error(f"Could not {what} on {base}: {exc}", "LABELS")
            QMessageBox.warning(
                self._window, "Label file not saved",
                f"Could not {what} on {base}: the label file could not be written ({exc}).\n\n"
                "Check that the disk is not full and the dataset folder is writable.",
            )
        return None

    def handle_propagate_attrs_toggle(self, enabled: bool) -> None:
        """Handle the 'Inter-frame label attribute propagation' toggle (persisted)."""
        self.attr_propagation_enabled = enabled
        self._persist_preferences(label_propagate_attrs=enabled)
        if enabled:
            self.statusMessage.emit(
                "Inter-frame attribute propagation enabled: attributes will be filled from adjacent frames.",
                4000,
            )
        else:
            self.statusMessage.emit("Attribute propagation disabled.", 2000)

    def handle_set_labeller_name(self) -> None:
        """Ask the labeller name recorded as ``by`` on what this person labels or reviews
        (preference 'labeller_name'); an empty name records user@host."""
        name, ok = QInputDialog.getText(
            self._window, "Labeller name",
            "Name recorded on the labels you create, edit or review.\n"
            f"Leave it empty to record {default_author()}.",
            text=self.labeller_name,
        )
        if not ok:
            return
        self.labeller_name = name.strip()
        set_labeller(self.labeller_name)
        self._persist_preferences(labeller_name=self.labeller_name)
        self.statusMessage.emit(f"Labels are recorded as made by {labeller()}.", 3000)

    def handle_show_covered_toggle(self, enabled: bool) -> None:
        """Show or hide the COVERED suggestions, the ones a label of the same class already
        covers (debug view, preference 'show_covered_suggestions'). Showing them turns the
        labels display on; a shown covered suggestion can only be rejected."""
        self.label_service.show_covered = enabled
        self._persist_preferences(show_covered_suggestions=enabled)
        if enabled and not self.view_state.show_labels:
            self.view_state.show_labels = True  # persists and redraws
        elif self.session.has_images():
            self._load_current()  # the overlay signature includes the flag
        self.statusMessage.emit(
            "Covered suggestions shown (debug)." if enabled else "Covered suggestions hidden.", 3000)

    def outdated_notice(self, base: str, channel: str) -> Optional[str]:
        """Overlay warning for a channel of *base* whose suggestions came from another model
        or schema (LabelService.is_outdated); None otherwise or without a schema."""
        if not self.label_service.is_ready:
            return None
        try:
            outdated = self.label_service.is_outdated(base, channel)
        except SuggestionFileError:
            return None  # logged by SuggestionStore; the overlay shows no suggestions either
        return OUTDATED_SUGGESTIONS_NOTICE if outdated else None

    def _trigger_attr_propagation(self, base: str, channel: str) -> None:
        """Exchange class attributes between *base* and its adjacent frames.

        Only empty attributes are filled (as suggestions); a contradiction with a
        value a person set is flagged on the box, never applied
        (attribute_propagator). No-op when propagation is disabled.
        """
        if not self.attr_propagation_enabled:
            return
        result = self._change_labels(
            base, "fill attributes from adjacent frames",
            lambda: propagate_to_neighbours(self.label_service, base, channel, self.session.get_all_bases()),
        )
        if result is None:
            return
        changed = set(result.filled) | set(result.conflicts)
        if not changed:
            return
        for changed_base in changed:
            self._invalidate_overlay_cache(changed_base)
        self._load_current()
        parts = []
        if result.filled:
            parts.append(f"Suggested attributes for {sum(result.filled.values())} annotation(s) from adjacent frames.")
        if result.conflicts:
            parts.append(
                f"{sum(result.conflicts.values())} annotation(s) disagree with an adjacent frame "
                "(marked ⚠: open the box to check it)."
            )
        self.statusMessage.emit(" ".join(parts), 5000)

    def toggle_auto_label_mode(self, enabled: bool) -> None:
        """Toggle auto-labelling mode programmatically."""
        if hasattr(self.ui, "action_label_auto_mode"):
            self.ui.action_label_auto_mode.setChecked(enabled)

    def run_auto_label_on_current(self) -> None:
        """Detect on the current image unless it has suggestions (silent, no popups).

        Called automatically in auto-label mode after every navigation. Stored suggestions
        of any status (from an earlier session or a CLI run, reviewed or not) are kept as
        they are; an image without any (LabelService.has_suggestions: never detected, the
        detector found nothing, or its suggestions were cleared, and what a person reviewed
        there, kept by the clear, then filters the new detection) is detected under auto
        mode's run, at most once per
        auto-label session. Nothing runs while "Run labelling on dataset…" runs (it uses the
        detector); auto mode is turned off when no detector can be loaded, and a detection
        error is reported in the status bar.
        """
        if not self.auto_label_active or self._batch is not None:
            return
        if not self._require_detector():
            self.auto_label_active = False
            self.update_labeling_views()
            self._sync_action_states()
            self.statusMessage.emit("Auto label mode off: no detection model is loaded.", 5000)
            return
        base = self._get_current_base()
        if not base:
            return
        channel = self._label_channel()
        # Skip images already processed in this auto-label session or with suggestions of any
        # status: detecting again would drop the reviewed ones (a deleted label would no
        # longer reject its suggestion)
        key = (base, channel)
        if key in self._auto_detected_bases or self.label_service.has_suggestions(base, channel):
            return
        img_path = self._label_image_path(base)
        if not img_path or not img_path.exists():
            return
        task_id = config.progress_task_label_detect
        try:
            with self._detecting():
                self.progress_tracker.set_busy(task_id, "Auto-detecting\u2026")
                QApplication.processEvents()
                result = self._suggest_in_session_run(base, channel)
        except Exception as exc:
            log_error(f"Auto-detection failed for {channel}:{base}: {exc}", "LABELS")
            self.statusMessage.emit(f"Auto-detection failed for {channel}:{base}: {exc}", 5000)
            return
        finally:
            self.progress_tracker.finish(task_id)
        self._auto_detected_bases.add(key)
        if result.pending:
            self.statusMessage.emit(
                f"Auto-detected {result.pending} objects to review.", 2000,
            )
            self._invalidate_overlay_cache(base)
            self._load_image_pair(base)
        self._trigger_attr_propagation(base, channel)

    def handle_manual_selection_canceled(self, channel: str) -> None:  # noqa: ARG002
        if self.manual_label_mode:
            self.statusMessage.emit("Label selection cancelled.", 2000)

    def handle_manual_box_defined(self, channel: str, left: float, top: float, right: float, bottom: float) -> None:
        """Handle manual label box definition.

        The coordinates come in DISPLAY space (potentially aligned/undistorted).
        The dialog works in DISPLAY space for intuitive editing.
        Transformation to ORIGINAL image coordinates happens only when saving.
        """
        log_debug(f"box_defined signal: channel={channel}, display_coords=({left:.3f},{top:.3f},{right:.3f},{bottom:.3f})", "MANUAL_LABEL")
        if not self.manual_label_mode:
            log_debug("Ignored: manual_label_mode=False", "MANUAL_LABEL")
            return
        base = self._get_current_base()
        if not base or not self.session.dataset_path:
            log_debug(f"Ignored: base={base}, dataset_path={self.session.dataset_path}", "MANUAL_LABEL")
            return

        # Keep display coordinates for dialog (user edits what they see)
        display_left, display_top, display_right, display_bottom = left, top, right, bottom

        # Clamp coordinates to [0, 1]
        coords = [max(0.0, min(1.0, c)) for c in (display_left, display_top, display_right, display_bottom)]
        display_left, display_top, display_right, display_bottom = coords
        width = display_right - display_left
        height = display_bottom - display_top
        if width <= 0 or height <= 0:
            self.statusMessage.emit("Ignored zero-area box.", 2000)
            return

        x_center = display_left + width / 2
        y_center = display_top + height / 2

        log_debug(f"label_service.config present: {self.label_service.config is not None}", "MANUAL_LABEL")

        # Use full edit dialog for new annotations
        from frontend.widgets.label_edit_dialog import LabelEditDialog

        # Dialog works in DISPLAY coordinates (what user sees)
        bbox = (x_center, y_center, width, height)

        # Get the view for live preview
        view = self.lwir_view if channel == "lwir" else self.vis_view

        # Use VIEW size (display), not original image size
        view_size = view.get_pixmap_size()
        if not view_size:
            view_size = self.session.get_original_image_size(base, channel)

        # Callback for live bbox preview (in display coords)
        def on_bbox_changed(x1: float, y1: float, x2: float, y2: float) -> None:
            view.set_edit_highlight((x1, y1, x2, y2))

        # Set initial highlight
        on_bbox_changed(display_left, display_top, display_right, display_bottom)

        mapping = self.overlay_orchestrator.display_mapping(base, channel)
        try:
            result = LabelEditDialog.new_annotation(
                self._window, self.label_service.config, bbox,
                image_size=view_size,
                on_bbox_changed=on_bbox_changed,
                edge_check=mapping.touches_edge,
            )
        finally:
            # Clear highlight when dialog closes
            view.clear_edit_highlight()

        if not result:
            self.statusMessage.emit("Label entry cancelled.", 2000)
            return

        class_id = result["class_id"]  # resolved by the dialog (LabelConfig.resolve_class)
        display_bbox = result.get("bbox", bbox)  # In DISPLAY coordinates
        attributes = result.get("attributes", {})

        # Display bbox -> original image coordinates for storage
        stored_bbox = mapping.to_original(display_bbox)
        if stored_bbox is None:
            self.statusMessage.emit("Ignored box outside the image.", 2000)
            return
        orig_x, orig_y, orig_width, orig_height = stored_bbox

        log_debug(f"Final original coords: center=({orig_x:.3f},{orig_y:.3f}) size=({orig_width:.3f},{orig_height:.3f})", "MANUAL_LABEL")

        try:
            added = self._change_labels(
                base, "add the label",
                lambda: self.label_service.add_manual(base, channel, class_id, stored_bbox, attributes),
            )
        except ValueError as exc:
            QMessageBox.warning(self._window, "Label attributes", str(exc))
            return
        if added is None:
            return
        log_info(
            f"Added manual label: {channel}/{base} class={class_id} "
            f"box=({orig_x:.3f},{orig_y:.3f},{orig_width:.3f},{orig_height:.3f}) attrs={attributes}",
            "MANUAL_LABEL"
        )

        self._invalidate_overlay_cache(base)
        self._load_current()
        self.statusMessage.emit(f"Added label to {channel}:{base}.", 3000)
        self._trigger_attr_propagation(base, channel)

    def handle_manual_delete_request(self, channel: str, x_norm: float, y_norm: float, global_pos) -> None:
        """Right-click menu for the labels and suggestions under the cursor.

        A suggestion can be accepted, edited (accepted with changes) or rejected; a label
        can be edited or deleted. The click is in display coordinates, so the boxes are
        tested as the view shows them (LabelService.items_at).
        """
        if not self.manual_label_mode and not self.auto_label_active:
            return
        base = self._get_current_base()
        if not base or not self.session.dataset_path:
            return

        menu = QMenu(self._window)
        mapping = self.overlay_orchestrator.display_mapping(base, channel)
        refs = self.label_service.items_at(
            base, channel, x_norm, y_norm, to_display=mapping.to_display,
            include_covered=self.label_service.show_covered,
        )
        suggestions = [ref for ref in refs if ref.kind == "suggestion"]
        labels = [ref for ref in refs if ref.kind == "label"]
        # Only a pending suggestion can become a label; a covered one (shown with
        # show_covered) can only be rejected
        pending = [ref for ref in suggestions if ref.item.status == SuggestionStatus.PENDING]
        editable = [ref for ref in refs if ref.kind == "label" or ref.item.status == SuggestionStatus.PENDING]
        describe = self.label_service.describe
        # QAction -> what choosing it does
        choices: dict[Any, Callable[[], None]] = {}

        def add_entries(title: str, group: list[LabelRef], handler: Callable[[LabelRef], None]) -> None:
            """One entry per item; with several items under the cursor, in a sub-menu."""
            if not group:
                return
            if len(refs) == 1:
                choices[menu.addAction(f"{title}  {describe(group[0].item)}")] = lambda: handler(group[0])
                return
            kinds = {ref.kind for ref in group}
            count = f"{len(group)} pending" if kinds == {"suggestion"} else f"{len(group)} overlapping"
            sub_menu = menu.addMenu(f"{title}  ({count})")
            for ref in group:
                choices[sub_menu.addAction(describe(ref.item))] = lambda ref=ref: handler(ref)

        add_entries("✓ Accept label", pending, lambda ref: self._accept_suggestion(base, channel, ref))
        add_entries("Edit label", editable, lambda ref: self._edit_item(base, channel, ref))
        add_entries("✗ Reject label", suggestions, lambda ref: self._reject_suggestion(base, channel, ref))
        add_entries("Delete label", labels, lambda ref: self._delete_label(base, channel, ref))
        if refs:
            menu.addSeparator()
        # "Accept all" whenever the image has suggestions waiting, under the cursor or not
        if self.label_service.pending(base, channel):
            choices[menu.addAction("✓ Accept all labels on this image")] = lambda: self._accept_all(base, channel)
            menu.addSeparator()

        # Mode switching and exit actions
        switch_action = None
        if self.manual_label_mode:
            switch_action = menu.addAction("Switch to auto labelling mode")
            if switch_action is not None:
                switch_action.setShortcut("Ctrl+Shift+L")
                switch_action.setShortcutVisibleInContextMenu(True)
            exit_mode_action = menu.addAction("Exit manual labelling mode")
            exit_mode_action.setShortcut("Ctrl+L")
            exit_mode_action.setShortcutVisibleInContextMenu(True)
        elif self.auto_label_active:
            switch_action = menu.addAction("Switch to manual labelling mode")
            if switch_action is not None:
                switch_action.setShortcut("Ctrl+L")
                switch_action.setShortcutVisibleInContextMenu(True)
            exit_mode_action = menu.addAction("Exit auto labelling mode")
            exit_mode_action.setShortcut("Ctrl+Shift+L")
            exit_mode_action.setShortcutVisibleInContextMenu(True)
        else:
            exit_mode_action = None
        menu.addSeparator()
        menu.addAction("Cancel")

        chosen = menu.exec(global_pos)

        if chosen in choices:
            choices[chosen]()
        elif chosen is switch_action:
            if self.manual_label_mode:
                self.toggle_manual_label_mode(False)
                self.toggle_auto_label_mode(True)
            elif self.auto_label_active:
                self.toggle_auto_label_mode(False)
                self.toggle_manual_label_mode(True)
        elif chosen is exit_mode_action:
            if self.manual_label_mode:
                self.toggle_manual_label_mode(False)
            elif self.auto_label_active:
                self.toggle_auto_label_mode(False)

    def _suggestion_gone(self, base: str) -> None:
        """The suggestion picked in a menu or dialog is no longer there to review (the
        labelling run rewrote the image's suggestions meanwhile): redraw and say so."""
        self._labels_changed(base, "That suggestion was replaced by a newer detection; the image was redrawn.")

    def _labels_changed(self, base: str, message: str) -> None:
        """Redraw *base* after a change of its labels or suggestions and say what changed."""
        self._invalidate_overlay_cache(base)
        self._load_current()
        self.statusMessage.emit(message, 2000)

    def _accept_suggestion(self, base: str, channel: str, ref: LabelRef) -> None:
        if self._change_labels(
            base, "accept the label",
            lambda: self.label_service.accept(base, channel, ref.item_id),
        ):
            self._labels_changed(base, f"Accepted label {self.label_service.describe(ref.item)}.")

    def _accept_all(self, base: str, channel: str) -> None:
        count = self._change_labels(base, "accept the labels", lambda: self.label_service.accept_all(base, channel))
        if count:
            self._labels_changed(base, f"Accepted {count} label(s).")

    def _reject_suggestion(self, base: str, channel: str, ref: LabelRef) -> None:
        rejected = self._change_labels(
            base, "reject the label",
            lambda: self.label_service.reject(base, channel, ref.item_id),
        )
        if rejected:
            self._labels_changed(base, f"Rejected label {self.label_service.describe(ref.item)}.")
        elif rejected is False:
            self._suggestion_gone(base)  # no unreviewed suggestion has the id any more

    def _delete_label(self, base: str, channel: str, ref: LabelRef) -> None:
        if self._change_labels(
            base, "delete the label",
            lambda: self.label_service.delete(base, channel, ref.item_id),
        ):
            self._labels_changed(base, f"Deleted label {self.label_service.describe(ref.item)}.")

    def _edit_item(self, base: str, channel: str, ref: LabelRef) -> None:
        """Open the edit dialog on a label or a suggestion.

        The box is stored in ORIGINAL coords, but displayed and edited in DISPLAY coords.
        Saving a suggestion accepts it with the changes; deleting it from the dialog
        rejects it.
        """
        from frontend.widgets.label_edit_dialog import LabelEditDialog

        is_suggestion = ref.kind == "suggestion"
        if is_suggestion:
            annotation = self._change_labels(
                base, "open the label",
                lambda: self.label_service.review_annotation(base, channel, ref.item_id),
            )
            if annotation is None:
                return
        else:
            annotation = ref.item

        # Get the view for the channel being edited
        view = self.lwir_view if channel == "lwir" else self.vis_view

        # Use VIEW size (display), not original image size
        view_size = view.get_pixmap_size()
        if not view_size:
            view_size = self.session.get_original_image_size(base, channel)

        # Box from ORIGINAL to DISPLAY coords (it was picked in this view, so it is in view)
        mapping = self.overlay_orchestrator.display_mapping(base, channel)
        display_bbox = mapping.to_display(annotation.bbox)
        if display_bbox is None:
            return
        disp_x, disp_y, disp_w, disp_h = display_bbox

        # Callback for live bbox preview (in display coords)
        def on_bbox_changed(x1: float, y1: float, x2: float, y2: float) -> None:
            view.set_edit_highlight((x1, y1, x2, y2))

        # Set initial highlight
        on_bbox_changed(disp_x - disp_w / 2, disp_y - disp_h / 2, disp_x + disp_w / 2, disp_y + disp_h / 2)

        # The dialog edits a copy with the display bbox
        display_annotation = replace(annotation, bbox=display_bbox)

        try:
            result = LabelEditDialog.edit_annotation(
                self._window, self.label_service.config, display_annotation,
                image_size=view_size,
                on_bbox_changed=on_bbox_changed,
                edge_check=mapping.touches_edge,
            )
        finally:
            # Clear highlight when dialog closes
            view.clear_edit_highlight()

        if not result:
            return
        if result.get("deleted"):
            if is_suggestion:
                self._reject_suggestion(base, channel, ref)
            else:
                self._delete_label(base, channel, ref)
            return

        new_class_id = result["class_id"]  # resolved by the dialog (LabelConfig.resolve_class)
        new_display_bbox = result.get("bbox")  # In DISPLAY coordinates; None keeps the box exactly
        new_attrs = result.get("attributes", {})
        reviewed = result.get("reviewed_attrs", ())

        # Display bbox back to original coordinates for storage
        new_bbox = mapping.to_original(new_display_bbox) if new_display_bbox else None
        if new_display_bbox and new_bbox is None:
            self.statusMessage.emit("Ignored box outside the image.", 2000)
            return

        if is_suggestion:
            def save() -> Any:
                return self.label_service.accept_edited(
                    base, channel, ref.item_id, class_id=new_class_id,
                    bbox=new_bbox or annotation.bbox, attributes=new_attrs, reviewed=reviewed,
                )
        else:
            def save() -> Any:
                return self.label_service.edit(
                    base, channel, ref.item_id, class_id=new_class_id, bbox=new_bbox,
                    attributes=new_attrs, reviewed=reviewed,
                )
        try:
            saved = self._change_labels(base, "save the label", save)
        except ValueError as exc:
            QMessageBox.warning(self._window, "Label attributes", str(exc))
            return
        if saved:
            self._labels_changed(base, f"Updated label to class {new_class_id}.")
            self._trigger_attr_propagation(base, channel)

    def toggle_manual_label_mode(self, enabled: bool) -> None:
        """Toggle manual labelling mode programmatically."""
        if hasattr(self.ui, "action_label_manual_mode"):
            self.ui.action_label_manual_mode.setChecked(enabled)

    def handle_label_current(self) -> None:
        if not require_images(self._window, "Labelling"):
            return
        base = self._get_current_base()
        if not base:
            return
        if self._waits_for_batch("Detecting on the current image"):
            return
        if not self._require_detector():
            return
        img_path = self._label_image_path(base)
        if not img_path or not img_path.exists():
            QMessageBox.information(self._window, "Labelling", "No image available for the selected channel.")
            return
        channel = self._label_channel()
        # Show progress while detection runs (blocks the UI thread but
        # the progress bar gives visual feedback before the heavy work).
        task_id = config.progress_task_label_detect
        try:
            with self._detecting():
                self.progress_tracker.set_busy(task_id, "Running detection model\u2026")
                QApplication.processEvents()  # flush so the bar appears
                result = self._suggest_in_own_run(base, channel)
        except Exception as exc:
            log_error(f"Detection failed for {channel}:{base}: {exc}", "LABELS")
            self.statusMessage.emit(f"Detection failed for {channel}:{base}: {exc}", 5000)
            return
        finally:
            self.progress_tracker.finish(task_id)
        self.statusMessage.emit(
            f"Detected {sum(result)} objects for {channel}:{base} ({result.pending} to review).", 3000)
        self._invalidate_overlay_cache(base)
        self._load_current()

    def _suggest_in_own_run(self, base: str, channel: str) -> SuggestResult:
        """Detect on *base* again under a run of its own (scope ``all``), ended right after
        (pruned with auto mode's runs, _prune_runs)."""
        try:
            return self.label_service.suggest_once(base, channel, origin=ORIGIN_GUI)
        finally:
            self._runs_to_prune = True

    def handle_label_dataset(self) -> None:
        """Ask the scope of a run over the open dataset or collection (AutolabelDialog, from
        plan_autolabel) and run it in the background with the loaded detector.

        A collection runs on every child dataset. The cancel button stops the run before its
        next image; each image is redrawn as its suggestions are written.
        """
        if self._batch is not None:
            self.statusMessage.emit("Labelling of the dataset is already running.", 3000)
            return
        if self._detections_running:
            # A detection on the current image is under way (it processes events): the
            # worker would use the same detector at the same time
            self.statusMessage.emit("Run labelling on dataset waits until the detection on the "
                                    "current image ends.", 4000)
            return
        if not require_images(self._window, "Labelling"):
            return
        if not self._require_detector():
            return
        if not self._schema_matches_file():
            return
        channel = self._label_channel()
        detector = self.label_service.detector
        model = detector[0].get_model_info()
        # The attribute model takes part only when the schema suggests attributes on the channel
        attribute_model = self.label_service.attribute_model
        if not self.label_service.config.suggested_attributes(channel):
            attribute_model = None
        dataset_path = Path(self.session.dataset_path)
        request = AutolabelRequest(
            paths=(dataset_path,), channel=channel, model_key=model.key,
            config_path=self.label_service.config.source_path, origin=ORIGIN_GUI,
            attribute_model_key=attribute_model.key if attribute_model else None,
        )
        # Planning reads every image's suggestion and label files
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            targets = open_datasets(dataset_path)
            plans = plan_autolabel(request, targets, detector=detector, attribute_model=attribute_model)
        except Exception as exc:  # noqa: BLE001 - an unreadable suggestion file or folder...
            log_error(f"Labelling of {dataset_path} could not be planned: {exc}", "LABELS")
            plans = None
            error = exc
        finally:
            QApplication.restoreOverrideCursor()
        if plans is None:
            QMessageBox.warning(self._window, "Run labelling on dataset",
                                f"The labelling of the dataset cannot start:\n{error}")
            return
        models = model.name + (f", and {attribute_model.spec.display_name} for attributes" if attribute_model else "")
        choice = AutolabelDialog.ask(self._window, plans, channel, models, dataset_path)
        if choice is None:
            return
        scope, forget_rejected = choice
        request = replace(request, scope=scope, forget_rejected=forget_rejected)
        self._start_batch(
            lambda reporter: run_autolabel(request, targets=targets, detector=detector,
                                           attribute_model=attribute_model, reporter=reporter),
            channel, dataset_path, "Labelling dataset…", sum(plan.total for plan in plans),
        )
        self.statusMessage.emit(f"Labelling channel {channel} in the background (scope {scope}).", 3000)

    def handle_suggest_label_attributes(self) -> None:
        """Fill the empty attributes the schema suggests in the labels of the open dataset or
        collection, on the detection channel, with the attribute model (run_label_attributes
        in the background, like "Run labelling on dataset…"). Nothing is detected; the
        values stay suggested until a person confirms them."""
        if self._batch is not None:
            self.statusMessage.emit("Labelling of the dataset is already running.", 3000)
            return
        if self._detections_running:
            self.statusMessage.emit("Suggesting attributes waits until the detection on the "
                                    "current image ends.", 4000)
            return
        if not require_images(self._window, "Labelling"):
            return
        if not self.label_service.is_ready:
            QMessageBox.information(self._window, "Labelling", "Configure a labels YAML first.")
            return
        channel = self._label_channel()
        title = "Suggest attributes for labels"
        if not self.label_service.config.suggested_attributes(channel):
            QMessageBox.information(
                self._window, title,
                f"The label schema suggests no attribute on the {channel} channel.\n\n"
                f"{describe_suggested_attributes(self.label_service.config)}",
            )
            return
        if not self._schema_matches_file(title):
            return
        if not self._confirm_compute_device():
            return
        # The loaded attribute model when attributes are on; else the runner creates one for
        # this run and unloads it at the end
        attribute_model = self.label_service.attribute_model
        spec = attribute_model.spec if attribute_model else attribute_model_spec(DEFAULT_ATTRIBUTE_MODEL)
        dataset_path = Path(self.session.dataset_path)
        request = AttributeRequest(paths=(dataset_path,), channel=channel,
                                   config_path=self.label_service.config.source_path,
                                   model_key=spec.key)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            targets = open_datasets(dataset_path)
            plans = plan_label_attributes(request, targets)
        except Exception as exc:  # noqa: BLE001 - an unreadable label file or folder...
            log_error(f"Attribute suggestion on {dataset_path} could not be planned: {exc}", "LABELS")
            QMessageBox.warning(self._window, title, f"The attribute suggestion cannot start:\n{exc}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        to_fill = sum(plan.to_fill for plan in plans if plan.locked_out is None)
        if not to_fill:
            QMessageBox.information(self._window, title,
                                    f"No {channel} label lacks an attribute the schema suggests.")
            return
        skipped = [dataset_display_name(plan.ref.path, dataset_path) for plan in plans if plan.locked_out]
        reply = QMessageBox.question(
            self._window, title,
            f"Suggest attributes with {spec.display_name} for the {channel} labels of "
            f"{to_fill} image(s)?\n\n{describe_suggested_attributes(self.label_service.config)}\n\n"
            "Only empty attributes are filled, and only when the model is very sure; the values stay "
            "suggested until someone confirms them. No box is added or changed."
            + (f"\n\nSkipped (in use): {', '.join(skipped)}" if skipped else ""),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._start_batch(
            lambda reporter: run_label_attributes(request, targets=targets, attribute_model=attribute_model,
                                                  reporter=reporter),
            channel, dataset_path, "Suggesting attributes…", sum(plan.total for plan in plans),
        )
        self.statusMessage.emit(f"Suggesting attributes for the {channel} labels in the background.", 3000)

    def _start_batch(self, job: Callable[[ProgressReporter], Union[AutolabelReport, AttributeReport]],
                     channel: str, dataset_path: Path, progress_text: str, steps: int) -> None:
        """Run *job* in the background (AutolabelRunnable): a progress bar of *steps* images,
        the cancel button, a redraw of each image it writes and its end (_on_batch_finished)."""
        runnable = AutolabelRunnable(job, channel, dataset_path)
        runnable.signals.progress.connect(self._on_batch_progress)
        runnable.signals.imageDone.connect(lambda name: self._on_batch_image_done(runnable, name))
        runnable.signals.failed.connect(
            lambda message: self.statusMessage.emit(f"Labelling of channel {channel} failed: {message}", 8000))
        runnable.signals.finished.connect(lambda report: self._on_batch_finished(runnable, report))
        self._batch = runnable
        task_id = config.progress_task_label_dataset
        self.progress_tracker.start(task_id, progress_text, steps)
        self._cancel_controller.register(task_id, runnable.cancel)
        self._on_cancel_state()
        self._thread_pool.start(runnable)

    def _schema_matches_file(self, title: str = "Run labelling on dataset") -> bool:
        """True when the label schema file is still the one loaded. The run reads the schema
        from its file (and records that file's sha256), while the detector keeps the prompts
        of the schema loaded; an edited file would make the run name a schema it did not use.
        A schema not loaded from a file is refused: the run has no file to read."""
        loaded = self.label_service.config
        if loaded.source_path is None:
            QMessageBox.information(
                self._window, title,
                "No label schema file is loaded.\n\n"
                "Load a label schema first (Labelling > Configure labels YAML), then run the labelling again.",
            )
            return False
        try:
            on_disk = LabelConfig.from_yaml(loaded.source_path).sha256
        except ValueError:
            on_disk = None
        if on_disk == loaded.sha256:
            return True
        QMessageBox.information(
            self._window, title,
            f"The label schema file changed since it was loaded:\n{loaded.source_path}\n\n"
            "Reload it first (Labelling > Reload labels config from source), then run the labelling again.",
        )
        return False

    def register_batch_cancel(self) -> None:
        """Register again the cancel of "Run labelling on dataset…" after the viewer cleared
        every cancel handler (a delete or restore), so the cancel button still stops it."""
        if self._batch is not None:
            self._cancel_controller.register(config.progress_task_label_dataset, self._batch.cancel)

    def _on_batch_progress(self, done: int, total: int, _name: str) -> None:
        # A no-op once the bar is finished (the cancel button finishes it at once)
        self.progress_tracker.update(config.progress_task_label_dataset, done, total)

    def _on_batch_image_done(self, runnable: AutolabelRunnable, name: str) -> None:
        """Redraw an image of the run as its suggestions are written (*name* as the viewer
        names it); the image shown is reloaded."""
        if not self._redraws_for(runnable):
            return
        self._invalidate_overlay_cache(name)
        if name == self._get_current_base():
            self._load_current()

    def _on_batch_finished(self, runnable: AutolabelRunnable,
                           report: Optional[Union[AutolabelReport, AttributeReport]]) -> None:
        """End of a run (always delivered): release its progress bar and cancel entry, say
        what it did and redraw (some images may have suggestions even when it failed)."""
        if self._batch is runnable:
            self._batch = None
        task_id = config.progress_task_label_dataset
        self.progress_tracker.finish(task_id)
        if self._cancel_controller.handler_for(task_id) == runnable.cancel:
            self._cancel_controller.unregister(task_id)
        self._on_cancel_state()
        if report is not None:
            channel = runnable.channel
            state = "cancelled" if report.cancelled else "finished"
            if isinstance(report, AttributeReport):
                message = (f"Attribute suggestion {state} for channel {channel}: {report.processed} image(s), "
                           f"{report.filled} label(s) with suggested attributes to review.")
            else:
                message = (f"Labelling {state} for channel {channel}: {report.processed} image(s) detected, "
                           f"{report.suggested} suggestion(s) to review.")
                if report.skipped:
                    message += f" {report.skipped} image(s) out of scope."
            if report.errors:
                failed = "Attribute suggestion" if isinstance(report, AttributeReport) else "Detection"
                message += f" {failed} failed on {len(report.errors)} image(s): see the log."
            # Only a collection's child can be locked out (the viewer holds what it opened)
            skipped = {refusal: sorted(dataset_display_name(path, runnable.dataset_path)
                                       for path, skip in report.locked_out.items() if skip.refusal is refusal)
                       for refusal in LockRefusal}
            self.statusMessage.emit(
                with_skipped_datasets(message, skipped[LockRefusal.IN_USE], skipped[LockRefusal.UNAVAILABLE],
                                      foreign=skipped[LockRefusal.FOREIGN]),
                8000 if report.errors or report.locked_out else 5000)
        if not self._redraws_for(runnable):
            return
        self._invalidate_overlay_cache()
        if self.session.has_images():
            self._load_current()

    def _redraws_for(self, runnable: AutolabelRunnable) -> bool:
        """A signal of *runnable* redraws only while its dataset is still the open one and the
        window is not closing (a redraw then would start background work again)."""
        return (not self._shut_down and self.session.dataset_path is not None
                and Path(self.session.dataset_path) == runnable.dataset_path)

    def _stop_batch(self) -> None:
        """Cancel "Run labelling on dataset…" and wait until its current image is done, so the
        detector is free; its finished is still handled later (event loop)."""
        runnable = self._batch
        if runnable is None:
            return
        runnable.cancel()
        if self._thread_pool.tryTake(runnable):
            runnable.drop_unstarted()  # it never started: no image to wait for
            log_info(f"Labelling of {runnable.dataset_path} stopped before it started", "LABELS")
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            runnable.wait()
        finally:
            QApplication.restoreOverrideCursor()
        log_info(f"Labelling of {runnable.dataset_path} stopped", "LABELS")

    def handle_clear_labels_current(self) -> None:
        base = self._get_current_base()
        if not base:
            return
        if not self.session.dataset_path:
            return
        if self._change_labels(base, "clear the labels", lambda: self.label_service.clear(base)) is None:
            return
        self._invalidate_overlay_cache(base)
        self._load_current()
        self.statusMessage.emit("Labels cleared for current image.", 3000)

    def handle_clear_suggestions(self) -> None:
        """Remove the stored suggestions (both channels) of the current image or of every image
        of the open dataset or collection.

        What a person reviewed is kept, so later runs do not propose it again: the rejected
        suggestions and the ones saved with another class (LabelService.clear_suggestions),
        unless the person asks to forget them too. Labels and the run history are never
        touched. A cleared image
        counts as without suggestions (LabelService.has_suggestions): "Run labelling on
        dataset…" detects it again (images without suggestions), and so does auto mode once
        it is turned on again (not in the current auto-label session).
        """
        if not require_images(self._window, "Clear suggestions"):
            return
        base = self._get_current_base()
        if not base:
            return
        if self._waits_for_batch("Clearing suggestions"):
            return
        choice = self._ask_clear_suggestions(base)
        if choice is None:
            return
        every_image, forget_rejected = choice
        bases = None if every_image else [base]
        target = Path(self.session.dataset_path).name if every_image else base
        removed = self._change_labels(
            target, "clear the suggestions",
            lambda: self.label_service.clear_suggestions(bases, forget_rejected=forget_rejected),
        )
        if removed is None:
            return
        if self.auto_label_active:
            cleared = self.session.get_all_bases() if every_image else [base]
            self._auto_detected_bases.update((b, ch) for b in cleared for ch in LABEL_CHANNELS)
        self._invalidate_overlay_cache(None if every_image else base)
        self._load_current()
        kept = ("reviewed ones forgotten too" if forget_rejected
                else "rejected and reclassified ones kept")
        self.statusMessage.emit(f"Removed {removed} suggestion(s) from {target} ({kept}).", 4000)

    def _ask_clear_suggestions(self, base: str) -> Optional[Tuple[bool, bool]]:
        """Ask what "Clear suggestions…" removes: (every image, forget what was reviewed);
        None when cancelled."""
        kind = "collection" if self.session.collection is not None else "dataset"
        box = QMessageBox(self._window)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Clear suggestions")
        box.setText(
            "Remove the detector's suggestions (both channels)?\n\n"
            "Labels are not touched. The cleared images count as without suggestions, so "
            "later runs detect them again. What you reviewed is kept, so those runs do not "
            "propose it again: the rejected suggestions and the ones saved with another class "
            "(a car saved as a heavy vehicle), unless you tick the box below."
        )
        current = box.addButton(f"Current image ({base})", QMessageBox.ButtonRole.AcceptRole)
        every = box.addButton(f"Every image of the {kind}", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        forget = QCheckBox("Also forget the rejected suggestions and the ones saved with another "
                           "class (later runs may propose them again)")
        box.setCheckBox(forget)
        box.exec()
        clicked = box.clickedButton()
        if clicked not in (current, every):
            return None
        return clicked is every, forget.isChecked()

    # ------------------------------------------------------------------
    # Label report
    # ------------------------------------------------------------------

    def handle_label_report(self) -> None:
        """Open a label report dialog for the current dataset/collection."""
        if not require_dataset(self._window, "Label report"):
            return
        summary = self.label_service.summary(force=False)
        title = f"Label report: {self.session.dataset_path.name}" if self.session.dataset_path else "Label report"
        dialog = LabelReportDialog(self._window, summary=summary, title=title,
                                   refresh_summary=lambda: self.label_service.summary(force=True))
        dialog.setModal(False)
        dialog.setWindowModality(Qt.WindowModality.NonModal)
        dialog.show()

    def handle_workspace_label_report(self) -> None:
        """Open a label report aggregated across all workspace datasets."""
        if not self._get_workspace_dir():
            QMessageBox.information(self._window, "Label report", "Open a workspace first.")
            return
        workspace_path = Path(self._get_workspace_dir())
        title = f"Label report: Workspace ({workspace_path.name})"
        dialog = LabelReportDialog(
            self._window, summary=self._workspace_label_summary(workspace_path), title=title,
            refresh_summary=lambda: self._workspace_label_summary(workspace_path, force=True),
        )
        dialog.setModal(False)
        dialog.setWindowModality(Qt.WindowModality.NonModal)
        dialog.show()

    def _workspace_label_summary(self, workspace_path: Path, *, force: bool = False) -> Dict[str, Any]:
        """Label summary merged over every dataset of the workspace (force: derive again)."""
        return summarize_datasets(discover_workspace(workspace_path).dataset_dirs(),
                                  config_path=self._preferred_label_yaml(), force=force)

    def _on_class_map_updated(self) -> None:
        self._invalidate_overlay_cache()
        if self.session.has_images():
            self._load_current()
