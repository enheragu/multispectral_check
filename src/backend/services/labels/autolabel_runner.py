"""The autolabel batch loop, shared by the GUI worker and scripts/autolabel_cli.py.

It suggests boxes on one channel of every image in scope of a set of datasets
(open_datasets refs: a dataset, the children of a collection, or a workspace) and stores
them through LabelService (labels/suggestions/, never a label file):

    request = AutolabelRequest(paths=(collection,), channel="visible", model_key="gdino-base",
                               config_path=schema)
    plan = plan_autolabel(request, open_datasets(collection))   # read-only (dry run, GUI dialog)
    report = run_autolabel(request, reporter=reporter)

Per dataset, run_autolabel takes the dataset's lock (dataset_lock.acquire_or_skip) just
before working on it and releases it right after; a dataset it cannot lock (held by
another process or another host, or read-only) is skipped and reported in
AutolabelReport.locked_out, and the run goes on. Under the lock it picks the images of
the scope (missing / outdated / all, see RUN_SCOPES), begins one autolabel run, suggests
image by image (an image that fails is recorded and the loop goes on), ends the run and
prunes the runs nothing cites any more (LabelService.prune_runs). The reporter shows the
progress (each image's step names it as the viewer does: "<child key>/<base>" in a
collection) and stops the loop when it is cancelled.

With an attribute model (AutolabelRequest.attribute_model_key), the suggestions also get
the attribute values the schema suggests on the channel (LabelService.suggest). The
attributes-only loop, run_label_attributes, fills instead the empty attributes of the
labels a person already validated (LabelService.suggest_label_attributes), under the same
per-dataset locking, progress and cancellation.

Who runs it (the labeller name) is process-wide (provenance.set_labeller), so it is not
part of the request. Qt-free; no DatasetSession, so the global app cache is never read
or written.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from backend.dataset_layout import namespaced_base
from backend.services import dataset_lock
from backend.services.collection import DatasetRef, open_datasets
from backend.services.dataset_lock import LockSkip
from backend.services.progress_reporter import NullReporter, ProgressReporter
from common.log_utils import log_error, log_info
from common.provenance import ORIGIN_CLI, ORIGIN_GUI

from .detection import ClassMapper, DetectionModel
from .detection.attribute_model import AttributeModel, create_attribute_model
from .detection.detector_factory import create_detector
from .label_service import LabelService
from .label_types import LABEL_CHANNELS, RUN_SCOPES

_ORIGINS = (ORIGIN_GUI, ORIGIN_CLI)


@dataclass(frozen=True)
class AutolabelRequest:
    """What to label and how.

    Attributes:
        paths: Dataset, collection or workspace folders (open_datasets) used when the
            caller passes no targets.
        channel: Channel to detect on ("visible" | "lwir").
        model_key: detector_factory key of the model (used when the caller passes no
            detector).
        config_path: Label schema YAML.
        weights: Weights file, for models that need one.
        scope: Images to label, one of RUN_SCOPES: without suggestions (missing), with
            suggestions from another model or schema (outdated), or every image (all).
        forget_rejected: Do not remember what was reviewed in earlier runs (the rejections
            and the suggestions saved with another class, LabelService.suggest).
        origin: Where the run was launched (ORIGIN_GUI or ORIGIN_CLI).
        confidence_threshold: Override of the model's default threshold, for the model
            created from the request; refused (ValueError) together with a detector passed
            by the caller, which keeps its own.
        pause_s: Seconds to sleep after each image (to share the GPU).
        vram_fraction: Fraction of the GPU memory this process may use (CUDA only).
        attribute_model_key: attribute_model key of the model that suggests attribute
            values with the boxes; None for boxes only. Used when the caller passes no
            detector; with one, the attribute model passed must be this one.
    """
    paths: Tuple[Path, ...]
    channel: str
    model_key: str
    config_path: Path
    weights: Optional[Path] = None
    scope: str = "missing"
    forget_rejected: bool = False
    origin: str = ORIGIN_CLI
    confidence_threshold: Optional[float] = None
    pause_s: float = 0.0
    vram_fraction: Optional[float] = None
    attribute_model_key: Optional[str] = None

    def __post_init__(self) -> None:
        if self.channel not in LABEL_CHANNELS:
            raise ValueError(f"Unknown channel {self.channel!r} (expected one of {', '.join(LABEL_CHANNELS)})")
        if self.scope not in RUN_SCOPES:
            raise ValueError(f"Unknown scope {self.scope!r} (expected one of {', '.join(RUN_SCOPES)})")
        if self.origin not in _ORIGINS:
            raise ValueError(f"Unknown run origin {self.origin!r} (expected one of {', '.join(_ORIGINS)})")
        if self.pause_s < 0:
            raise ValueError(f"pause_s must be >= 0, got {self.pause_s}")
        if self.vram_fraction is not None and not 0 < self.vram_fraction <= 1:
            raise ValueError(f"vram_fraction must be in (0, 1], got {self.vram_fraction}")


@dataclass(frozen=True)
class TargetPlan:
    """What a run would do on one dataset.

    total counts the active images that have the request's channel (trashed images are
    not in the loader); with_suggestions, outdated and labelled count among them the ones
    with suggestions (LabelService.has_suggestions), with outdated suggestions and with
    labels in that channel. locked_out (plan_autolabel only) says why the run would skip
    the dataset now (dataset_lock.probe_skip), None when it could lock it.
    """
    ref: DatasetRef
    total: int
    to_process: List[str]
    with_suggestions: int
    outdated: int
    labelled: int
    locked_out: Optional[LockSkip] = None


@dataclass(frozen=True)
class ImageError:
    """An image whose suggestion failed (the run went on with the next one)."""
    dataset: Path
    base: str
    message: str


@dataclass
class AutolabelReport:
    """Outcome of run_autolabel.

    processed: images whose suggestions were stored; suggested: their new pending
    suggestions; skipped: images out of the scope; runs: the run id begun in each
    dataset with images in scope; locked_out: the datasets skipped because they could not
    be locked, and why.
    """
    processed: int = 0
    suggested: int = 0
    skipped: int = 0
    errors: List[ImageError] = field(default_factory=list)
    cancelled: bool = False
    runs: Dict[Path, str] = field(default_factory=dict)
    locked_out: Dict[Path, LockSkip] = field(default_factory=dict)


def plan_autolabel(
    request: AutolabelRequest,
    targets: Sequence[DatasetRef],
    *,
    detector: Optional[Tuple[DetectionModel, ClassMapper]] = None,
    attribute_model: Optional[AttributeModel] = None,
) -> List[TargetPlan]:
    """What run_autolabel would do on each target; reads only, takes no lock.

    Outdated suggestions are found as LabelService.is_outdated does: against the schema,
    the detector's model key and the attribute model, and their weights revisions only
    when they are loaded ones (models built from the request are never loaded here).

    Raises:
        ValueError: the schema or a model is invalid, or the models passed do not fit the
            request (_label_service).
    """
    service, owns_models = _label_service(request, detector, attribute_model)
    try:
        plans = []
        for ref in targets:
            service.open(ref.path, ref.loader)
            plan = _plan_target(service, ref, request)
            service.close()
            plans.append(replace(plan, locked_out=dataset_lock.probe_skip(ref.path)))
        return plans
    finally:
        if owns_models:
            service.unload_detector()


def run_autolabel(
    request: AutolabelRequest,
    *,
    targets: Optional[Sequence[DatasetRef]] = None,
    detector: Optional[Tuple[DetectionModel, ClassMapper]] = None,
    attribute_model: Optional[AttributeModel] = None,
    reporter: Optional[ProgressReporter] = None,
) -> AutolabelReport:
    """Suggest on the images in scope of every target, one autolabel run per dataset.

    *targets* defaults to the datasets under request.paths (open_datasets). *detector* is
    the (model, class mapper) pair to use, e.g. the GUI's loaded one, with its
    *attribute_model* (the request's attribute_model_key says whether there is one);
    without them the request's models are created (detector_factory, attribute_model) and
    unloaded at the end. The reporter shows one step per image of the targets and its
    cancellation stops the loop before the next image; the run being processed records
    cancelled.

    Raises:
        ValueError: a path is not a folder (open_datasets), the schema or a model is
            invalid, or the models passed do not fit the request (_label_service).
        Whatever a model raises while loading (when the first dataset locked needs it):
            the runs already ended stay recorded.
    """
    if targets is None:
        targets = [ref for path in request.paths for ref in open_datasets(path)]
    reporter = reporter or NullReporter()
    report = AutolabelReport()
    service, owns_models = _label_service(request, detector, attribute_model)
    sizes = [len(_channel_bases(ref, request.channel)) for ref in targets]
    reporter.start(sum(sizes), f"Autolabel {request.channel}")
    share_gpu = _gpu_share(request.vram_fraction)
    try:
        _each_locked_dataset(targets, sizes, reporter, report,
                             lambda ref: _run_target(service, ref, request, reporter, report, share_gpu))
    finally:
        reporter.finish()
        if owns_models:
            service.unload_detector()
    log_info(f"Autolabel {request.channel}: {report.processed} image(s), {report.suggested} "
             f"suggestion(s), {len(report.errors)} error(s), {len(report.locked_out)} dataset(s) locked out"
             f"{', cancelled' if report.cancelled else ''}", "LABELS")
    return report


@dataclass(frozen=True)
class AttributeRequest:
    """Which labels to suggest attributes for (run_label_attributes).

    Attributes:
        paths: Dataset, collection or workspace folders (open_datasets) used when the
            caller passes no targets.
        channel: Channel whose labels are filled ("visible" | "lwir").
        config_path: Label schema YAML (its ``suggest`` blocks say what is suggested).
        model_key: attribute_model key (used when the caller passes no model).
        pause_s: Seconds to sleep after each image whose labels the model looked at.
        vram_fraction: Fraction of the GPU memory this process may use (CUDA only).
    """
    paths: Tuple[Path, ...]
    channel: str
    config_path: Path
    model_key: str
    pause_s: float = 0.0
    vram_fraction: Optional[float] = None

    def __post_init__(self) -> None:
        if self.channel not in LABEL_CHANNELS:
            raise ValueError(f"Unknown channel {self.channel!r} (expected one of {', '.join(LABEL_CHANNELS)})")
        if self.pause_s < 0:
            raise ValueError(f"pause_s must be >= 0, got {self.pause_s}")
        if self.vram_fraction is not None and not 0 < self.vram_fraction <= 1:
            raise ValueError(f"vram_fraction must be in (0, 1], got {self.vram_fraction}")


@dataclass
class AttributeReport:
    """Outcome of run_label_attributes.

    processed: images whose labels were looked at; filled: labels that got a value;
    locked_out: the datasets skipped because they could not be locked, and why.
    """
    processed: int = 0
    filled: int = 0
    errors: List[ImageError] = field(default_factory=list)
    cancelled: bool = False
    locked_out: Dict[Path, LockSkip] = field(default_factory=dict)


@dataclass(frozen=True)
class AttributePlan:
    """What run_label_attributes would do on one dataset: *total* active images with the
    channel, *to_fill* of them with a label that lacks an attribute the schema suggests
    (LabelService.has_attributes_to_suggest), and why it would be skipped now (None when it
    could be locked)."""
    ref: DatasetRef
    total: int
    to_fill: int
    locked_out: Optional[LockSkip] = None


def plan_label_attributes(request: AttributeRequest, targets: Sequence[DatasetRef]) -> List[AttributePlan]:
    """What run_label_attributes would do on each target; reads only, takes no lock and
    loads no model.

    Raises:
        ValueError: the schema is invalid or suggests no attribute on the channel, or the
            model key is unknown.
    """
    service = _attribute_service(request, None)
    plans = []
    for ref in targets:
        service.open(ref.path, ref.loader)
        bases = _channel_bases(ref, request.channel)
        to_fill = sum(1 for base in bases if service.has_attributes_to_suggest(base, request.channel))
        service.close()
        plans.append(AttributePlan(ref, len(bases), to_fill, dataset_lock.probe_skip(ref.path)))
    return plans


def run_label_attributes(
    request: AttributeRequest,
    *,
    targets: Optional[Sequence[DatasetRef]] = None,
    attribute_model: Optional[AttributeModel] = None,
    reporter: Optional[ProgressReporter] = None,
) -> AttributeReport:
    """Fill the empty attributes the schema suggests on the request's channel, in the labels
    of every image of the targets (LabelService.suggest_label_attributes).

    No box is detected, added or changed. *attribute_model* is the model to use (e.g. the
    GUI's loaded one); without it the request's model is created and unloaded at the end.
    Each dataset is locked while its labels are filled, as in run_autolabel; the reporter
    shows one step per image, and its cancellation stops before the next image.

    Raises:
        ValueError: a path is not a folder (open_datasets), the schema is invalid or
            suggests no attribute on the channel, or the model passed is not the request's.
        Whatever the model raises while loading (before the first image that needs it).
    """
    if targets is None:
        targets = [ref for path in request.paths for ref in open_datasets(path)]
    owns_model = attribute_model is None
    service = _attribute_service(request, attribute_model)
    reporter = reporter or NullReporter()
    report = AttributeReport()
    sizes = [len(_channel_bases(ref, request.channel)) for ref in targets]
    reporter.start(sum(sizes), f"Attributes {request.channel}")
    share_gpu = _gpu_share(request.vram_fraction)
    try:
        _each_locked_dataset(targets, sizes, reporter, report,
                             lambda ref: _attribute_target(service, ref, request, reporter, report, share_gpu))
    finally:
        reporter.finish()
        if owns_model:
            service.set_attribute_model(None)
    log_info(f"Attributes {request.channel}: {report.processed} image(s), {report.filled} label(s) "
             f"filled, {len(report.errors)} error(s), {len(report.locked_out)} dataset(s) locked out"
             f"{', cancelled' if report.cancelled else ''}", "LABELS")
    return report


def _attribute_service(request: AttributeRequest, attribute_model: Optional[AttributeModel]) -> LabelService:
    """A LabelService with the request's schema and *attribute_model* (created from the
    request when None; not loaded).

    Raises:
        ValueError: the schema is invalid or suggests no attribute on the channel, the model
            key is unknown, or the model passed is not the request's.
    """
    service = LabelService()
    service.load_config(request.config_path)
    if not service.config.suggested_attributes(request.channel):
        raise ValueError(f"The label schema {request.config_path} suggests no attribute "
                         f"on the {request.channel} channel")
    if attribute_model is None:
        attribute_model = create_attribute_model(request.model_key)
    elif attribute_model.key != request.model_key:
        raise ValueError(f"The attribute model passed ({attribute_model.key}) is not the "
                         f"request's ({request.model_key})")
    service.set_attribute_model(attribute_model)
    return service


def _gpu_share(fraction: Optional[float]) -> Callable[[], None]:
    """A function that applies the GPU share *fraction* once, right before a model is first
    loaded (in a dataset that could be locked), so CUDA is not initialised when no dataset
    can be locked. A no-op without a fraction."""
    pending = [fraction]

    def share_gpu() -> None:
        if pending[0] is not None:
            _limit_vram(pending[0])
            pending[0] = None

    return share_gpu


def _each_locked_dataset(
    targets: Sequence[DatasetRef],
    sizes: Sequence[int],
    reporter: ProgressReporter,
    report: Union[AutolabelReport, AttributeReport],
    work: Callable[[DatasetRef], None],
) -> None:
    """Call *work* on each target while holding its lock; a target that cannot be locked is
    skipped (report.locked_out, its *sizes* steps advanced). Stops when the reporter is
    cancelled or *work* records report.cancelled."""
    for ref, size in zip(targets, sizes):
        if reporter.is_cancelled():
            report.cancelled = True
            break
        lock = dataset_lock.acquire_or_skip(ref.path)
        if isinstance(lock, LockSkip):
            report.locked_out[ref.path] = lock
            reporter.advance(size)
            continue
        with lock:
            work(ref)
        if report.cancelled:
            break


def _label_service(
    request: AutolabelRequest,
    detector: Optional[Tuple[DetectionModel, ClassMapper]],
    attribute_model: Optional[AttributeModel],
) -> Tuple[LabelService, bool]:
    """A LabelService with the request's schema and models, and True when the models were
    created here from the request (detector_factory, attribute_model; not loaded yet).

    Raises:
        ValueError: a confidence threshold together with a *detector* passed in (it keeps
            its own), an *attribute_model* without its detector, or one that is not the
            request's attribute_model_key.
    """
    if detector is not None and request.confidence_threshold is not None:
        raise ValueError("A confidence threshold applies to the model created from the request, "
                         "not to a detector passed in")
    service = LabelService()
    service.load_config(request.config_path)
    owns_models = detector is None
    if owns_models:
        if attribute_model is not None:
            raise ValueError("An attribute model can only be passed together with its detector")
        detector = create_detector(
            request.model_key,
            label_config=service.config,
            file_path=str(request.weights) if request.weights is not None else None,
            confidence_threshold=request.confidence_threshold,
        )
        if request.attribute_model_key is not None:
            attribute_model = create_attribute_model(request.attribute_model_key)
    elif (attribute_model.key if attribute_model else None) != request.attribute_model_key:
        raise ValueError(f"The attribute model passed ({attribute_model.key if attribute_model else None}) "
                         f"is not the request's ({request.attribute_model_key})")
    service.set_detector(*detector)
    service.set_attribute_model(attribute_model)
    return service, owns_models


def _channel_bases(ref: DatasetRef, channel: str) -> List[str]:
    """Active images of the dataset that have *channel* (the loader omits trashed ones)."""
    return [base for base in ref.loader.image_bases if channel in ref.loader.channel_map[base]]


def _plan_target(service: LabelService, ref: DatasetRef, request: AutolabelRequest) -> TargetPlan:
    """The plan of *ref*, open in *service*."""
    channel = request.channel
    bases = _channel_bases(ref, channel)
    suggested = [base for base in bases if service.has_suggestions(base, channel)]
    outdated = [base for base in suggested if service.is_outdated(base, channel)]
    if request.scope == "missing":
        done = set(suggested)
        to_process = [base for base in bases if base not in done]
    elif request.scope == "outdated":
        to_process = outdated
    else:
        to_process = list(bases)
    return TargetPlan(
        ref=ref,
        total=len(bases),
        to_process=to_process,
        with_suggestions=len(suggested),
        outdated=len(outdated),
        labelled=sum(1 for base in bases if service.annotations(base, channel)),
    )


def _run_target(
    service: LabelService,
    ref: DatasetRef,
    request: AutolabelRequest,
    reporter: ProgressReporter,
    report: AutolabelReport,
    share_gpu: Callable[[], None],
) -> None:
    """Suggest on the images in scope of *ref* (held by the caller) under one run of the
    service's models; *share_gpu* is called before each load of them."""
    channel = request.channel
    service.open(ref.path, ref.loader)
    try:
        if request.scope == "outdated":
            # Weights revisions are known once loaded: load before picking outdated images.
            share_gpu()
            service.load_models(channel)
        plan = _plan_target(service, ref, request)
        skipped = plan.total - len(plan.to_process)
        report.skipped += skipped
        reporter.advance(skipped)
        if not plan.to_process:
            return
        share_gpu()  # begin_run loads the models
        run_id = service.begin_run(origin=request.origin, channel=channel, scope=request.scope)
        report.runs[ref.path] = run_id
        processed = errors = 0
        try:
            for base in plan.to_process:
                if reporter.is_cancelled():
                    report.cancelled = True
                    break
                try:
                    result = service.suggest(base, channel, run_id=run_id,
                                             forget_rejected=request.forget_rejected)
                except Exception as exc:  # one bad image must not stop the run
                    log_error(f"Autolabel failed for {ref.path}: {channel}:{base}: {exc}", "LABELS")
                    report.errors.append(ImageError(ref.path, base, str(exc)))
                    errors += 1
                else:
                    processed += 1
                    report.suggested += result.pending
                reporter.advance(suffix=namespaced_base(ref.key, base))
                if request.pause_s:
                    time.sleep(request.pause_s)
        finally:
            report.processed += processed
            service.end_run(run_id, images=processed, errors=errors, cancelled=report.cancelled)
        service.prune_runs()
    finally:
        service.close()


def _attribute_target(
    service: LabelService,
    ref: DatasetRef,
    request: AttributeRequest,
    reporter: ProgressReporter,
    report: AttributeReport,
    share_gpu: Callable[[], None],
) -> None:
    """Fill the label attributes of the images of *ref* (held by the caller); an image that
    fails is recorded and the loop goes on. The model is loaded before the first image that
    needs it (after *share_gpu*), outside the per-image errors: a model that cannot load
    stops the run, as in run_autolabel, instead of failing every image."""
    channel = request.channel
    model = service.attribute_model
    service.open(ref.path, ref.loader)
    try:
        for base in _channel_bases(ref, channel):
            if reporter.is_cancelled():
                report.cancelled = True
                break
            if not model.is_loaded and service.has_attributes_to_suggest(base, channel):
                share_gpu()
                model.load()
            try:
                filled = service.suggest_label_attributes(base, channel)
            except Exception as exc:  # one bad image must not stop the loop
                log_error(f"Attribute suggestion failed for {ref.path}: {channel}:{base}: {exc}", "LABELS")
                report.errors.append(ImageError(ref.path, base, str(exc)))
            else:
                report.processed += 1
                report.filled += filled
                if filled and request.pause_s:
                    time.sleep(request.pause_s)
            reporter.advance(suffix=namespaced_base(ref.key, base))
    finally:
        service.close()


def _limit_vram(fraction: float) -> None:
    """Cap this process's share of the GPU memory (CUDA only; torch imported only here)."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(fraction)
        log_info(f"GPU memory limited to {fraction:.0%} for this process", "LABELS")
