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

Who runs it (the labeller name) is process-wide (provenance.set_labeller), so it is not
part of the request. Qt-free; no DatasetSession, so the global app cache is never read
or written.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from backend.dataset_layout import namespaced_base
from backend.services import dataset_lock
from backend.services.collection import DatasetRef, open_datasets
from backend.services.dataset_lock import LockSkip
from backend.services.progress_reporter import NullReporter, ProgressReporter
from common.log_utils import log_error, log_info
from common.provenance import ORIGIN_CLI, ORIGIN_GUI

from .detection import ClassMapper, DetectionModel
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
) -> List[TargetPlan]:
    """What run_autolabel would do on each target; reads only, takes no lock.

    Outdated suggestions are found as LabelService.is_outdated does: against the schema
    and the detector's model key, and its weights revision only when *detector* is a
    loaded one (a detector built from the request is never loaded here).

    Raises:
        ValueError: the schema or the model is invalid, or the request has a confidence
            threshold and *detector* is passed.
    """
    service, _model, owns_detector = _label_service(request, detector)
    try:
        plans = []
        for ref in targets:
            service.open(ref.path, ref.loader)
            plan = _plan_target(service, ref, request)
            service.close()
            plans.append(replace(plan, locked_out=dataset_lock.probe_skip(ref.path)))
        return plans
    finally:
        if owns_detector:
            service.unload_detector()


def run_autolabel(
    request: AutolabelRequest,
    *,
    targets: Optional[Sequence[DatasetRef]] = None,
    detector: Optional[Tuple[DetectionModel, ClassMapper]] = None,
    reporter: Optional[ProgressReporter] = None,
) -> AutolabelReport:
    """Suggest on the images in scope of every target, one autolabel run per dataset.

    *targets* defaults to the datasets under request.paths (open_datasets). *detector* is
    the (model, class mapper) pair to use, e.g. the GUI's loaded one; without it the
    request's model is created (detector_factory) and unloaded at the end. The reporter
    shows one step per image of the targets and its cancellation stops the loop before
    the next image; the run being processed records cancelled.

    Raises:
        ValueError: a path is not a folder (open_datasets), the schema or the model is
            invalid, or the request has a confidence threshold and *detector* is passed.
        Whatever the detector raises while loading (when the first dataset locked needs it):
            the runs already ended stay recorded.
    """
    if targets is None:
        targets = [ref for path in request.paths for ref in open_datasets(path)]
    reporter = reporter or NullReporter()
    report = AutolabelReport()
    service, model, owns_detector = _label_service(request, detector)
    sizes = [len(_channel_bases(ref, request.channel)) for ref in targets]
    reporter.start(sum(sizes), f"Autolabel {request.channel}")
    pending_share = request.vram_fraction  # None once applied

    def share_gpu() -> None:
        """Apply the GPU share once, right before the model is first loaded (in a dataset
        that could be locked), so CUDA is not initialised when no dataset can be locked."""
        nonlocal pending_share
        if pending_share is not None:
            _limit_vram(pending_share)
            pending_share = None

    try:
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
                _run_target(service, model, ref, request, reporter, report, share_gpu)
            if report.cancelled:
                break
    finally:
        reporter.finish()
        if owns_detector:
            service.unload_detector()
    log_info(f"Autolabel {request.channel}: {report.processed} image(s), {report.suggested} "
             f"suggestion(s), {len(report.errors)} error(s), {len(report.locked_out)} dataset(s) locked out"
             f"{', cancelled' if report.cancelled else ''}", "LABELS")
    return report


def _label_service(
    request: AutolabelRequest, detector: Optional[Tuple[DetectionModel, ClassMapper]],
) -> Tuple[LabelService, DetectionModel, bool]:
    """A LabelService with the request's schema and detector, the detector, and True when
    it was created here from the request (detector_factory; not loaded yet)."""
    if detector is not None and request.confidence_threshold is not None:
        raise ValueError("A confidence threshold applies to the model created from the request, "
                         "not to a detector passed in")
    service = LabelService()
    service.load_config(request.config_path)
    owns_detector = detector is None
    if owns_detector:
        detector = create_detector(
            request.model_key,
            label_config=service.config,
            file_path=str(request.weights) if request.weights is not None else None,
            confidence_threshold=request.confidence_threshold,
        )
    service.set_detector(*detector)
    return service, detector[0], owns_detector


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
    model: DetectionModel,
    ref: DatasetRef,
    request: AutolabelRequest,
    reporter: ProgressReporter,
    report: AutolabelReport,
    share_gpu: Callable[[], None],
) -> None:
    """Suggest on the images in scope of *ref* (held by the caller) under one run of
    *model*, the service's detector; *share_gpu* is called before each load of it."""
    channel = request.channel
    service.open(ref.path, ref.loader)
    try:
        if request.scope == "outdated":
            # The weights revision is known once loaded: load before picking outdated images.
            share_gpu()
            model.load()
        plan = _plan_target(service, ref, request)
        skipped = plan.total - len(plan.to_process)
        report.skipped += skipped
        reporter.advance(skipped)
        if not plan.to_process:
            return
        share_gpu()  # begin_run loads the model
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


def _limit_vram(fraction: float) -> None:
    """Cap this process's share of the GPU memory (CUDA only; torch imported only here)."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(fraction)
        log_info(f"GPU memory limited to {fraction:.0%} for this process", "LABELS")
