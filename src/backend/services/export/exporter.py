"""Dataset export orchestrator.

Walks selected datasets, applies the image and label pipelines, and
writes the result to a target directory mirroring the workspace layout.
A ``.export_info.yaml`` with full provenance (who exported when, with which app
version: ``generated``; parameters, calibration, homography, parallax, and the label
schema each dataset's labels follow) is written at the root of the export. The exported
label files keep each label's provenance (label_pipeline.export_label_dict).

Each dataset's calibration is the one calibration_resolver gives it (own,
collection or workspace default, never mixed). ``.export_info.yaml`` records
it per dataset (``CalibrationResolution.record()``) and keeps the content of
every calibration applied once, in a top-level ``calibrations`` map keyed by
``<intrinsic sha256>+<extrinsic sha256>`` (``none`` for a missing file).
A calibration is applied only when the export uses it (a requested transform needs it, or it
projects the labels between the channels); only then must the images be the size it was
solved for. Otherwise the dataset is exported without it, as with a broken one.

The export goes to ``<output_dir>/<workspace>_export`` (export_folder). A folder that holds
files is refused, unless it holds an earlier export of this app and the request says to
replace it: then only that export's outputs (images, label files, ``.export_info.yaml`` and
``.export_in_progress.yaml``) are deleted before writing, never a file the export does not
write. An earlier export is a complete one (its ``.export_info.yaml``) or one that stopped
before the end (its ``.export_in_progress.yaml``, which lists the datasets it was writing:
written before any output, deleted once ``.export_info.yaml`` is written, so a folder left by
an export that failed or was killed can be replaced as well, and never looks complete).

Nothing is left out silently: an image that cannot be read, transformed or written counts in
the dataset's ``image_errors``, a label that does not reach the export in ``label_errors``,
and a ``.export_info.yaml`` that cannot be written stops the run (ExportError).

The orchestrator is GUI-agnostic: progress is reported via a callback
and cancellation is checked via another callback, so it can be driven
from a worker thread or a script.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2

from backend.dataset_layout import CHANNEL_DIR_NAMES
from backend.dataset_loader import IMAGE_EXTS, DatasetLoader
from backend.services.calibration.calibration_resolver import (
    CalibrationReadError,
    CalibrationResolution,
    CalibrationSource,
    LoadedCalibration,
    effective_square_size_mm,
    load_calibration,
    resolve_calibration,
)
from backend.services.calibration.channel_projection import maps_between_channels, other_channel
from backend.services.export.image_pipeline import (
    ExportImageError,
    TransformParams,
    calibration_size_mismatch,
    compute_export_homography,
    export_parallax_depth_m,
    export_projection,
    transform_aligned_pair,
    transform_image_single,
)
from backend.services.export.label_pipeline import build_exported_labels, export_label_dict
from backend.services.labels.label_storage import LabelFileError, LabelStorage
from backend.services.labels.label_types import LABEL_SOURCES, LabelConfig, resolve_labels_config
from common.log_utils import log_debug, log_error, log_info, log_warning
from common.provenance import ORIGIN_GUI, stamp
from common.yaml_utils import YamlReadError, load_yaml, save_yaml
from config import get_config

ProgressCB = Callable[[str, int, int], None]   # message, current, total

CancelCB = Callable[[], bool]                  # returns True if user cancelled

EXPORT_INFO_FILENAME = ".export_info.yaml"
# The marker of an export being written: ``datasets: [{path: <relative path>}]``, as in
# .export_info.yaml, plus its ``generated`` stamp. It is there only while the export runs, or
# after one that stopped before writing its .export_info.yaml.
EXPORT_IN_PROGRESS_FILENAME = ".export_in_progress.yaml"


class ExportError(Exception):
    """The export cannot be written as requested (its folder, or its ``.export_info.yaml``)."""


class ExportFolderError(ExportError):
    """The output folder cannot take the export: it holds files that are not an earlier export
    of this app, or an earlier export that was not to be replaced or cannot be removed."""


@dataclass
class DatasetExportPlan:
    """One dataset to export; its path and its position inside the workspace tree."""
    dataset_path: Path
    relative_path: Path  # Path under the export root (e.g. "set_a/25-12-17_12-52")


@dataclass
class ExportRequest:
    """Full configuration for an export run."""
    workspace_path: Path
    output_dir: Path                           # root for the export
    datasets: List[DatasetExportPlan]
    channels: Tuple[str, ...]                  # subset of CHANNEL_DIR_NAMES
    params: TransformParams = field(default_factory=TransformParams)
    # Where the export was launched (common.provenance ORIGIN_*), for the generated stamp
    # of .export_info.yaml. The default is the GUI's export dialog: any other caller (a
    # CLI or script) must pass its own origin, e.g. ORIGIN_CLI.
    origin: str = ORIGIN_GUI
    # Replace an earlier export of this app found in the output folder (export_folder):
    # its outputs are deleted first. Without it such a folder is refused.
    replace_previous: bool = False


@dataclass
class DatasetReport:
    """Per-dataset stats included in the .export_info.yaml."""
    relative_path: str
    images_lwir: int = 0
    images_visible: int = 0
    labels_total: int = 0
    skipped_no_calibration: bool = False
    skipped_marked_for_deletion: int = 0
    # Labels that did not reach the export, each logged: a label file that could not be read
    # (its image is exported without those labels) or written, and a label that could not
    # be brought onto an exported image (its projection or undistortion failed)
    label_errors: int = 0
    # Images (one per channel) not exported, each logged: unreadable, a requested transform
    # could not be applied (calibration lacking, size not the calibrated one, undistortion
    # failed, no overlap), the other image of an aligned pair is missing or unreadable, or
    # the file could not be written
    image_errors: int = 0
    error: Optional[str] = None
    # Depth (m) of the plane the channels were mapped through for this dataset (the
    # reference depth); None when parallax correction was off, or the channels were not
    # mapped (the calibration does not relate them).
    parallax_depth_m: Optional[float] = None
    # The calibration this dataset resolves to (CalibrationResolution.record()); None when
    # it could not be resolved.
    calibration: Optional[Dict[str, Any]] = None
    # Why that calibration was not applied although the dataset was exported (broken, or
    # nothing in the export uses it); None when it was applied, or there was none to apply.
    calibration_not_applied: Optional[str] = None
    # The label schema the dataset's labels follow (_label_schema_record); None when none
    # applies. One that cannot be read stops the dataset's export (``error``).
    label_schema: Optional[Dict[str, Any]] = None


@dataclass
class ExportResult:
    """Aggregate result of an export run."""
    output_root: Path
    datasets: List[DatasetReport] = field(default_factory=list)
    total_images: int = 0
    total_labels: int = 0
    cancelled: bool = False


def resolve_export_calibration(dataset_path: Path, workspace_path: Path) -> CalibrationResolution:
    """The calibration ``dataset_path`` exports with (resolve_calibration within the workspace).

    A dataset the resolver cannot place inside the workspace (for instance one reached through
    a symlink that points outside it) gives a broken resolution carrying the reason, so the
    export dialog shows it and the export treats it like any other broken calibration.
    """
    try:
        return resolve_calibration(dataset_path, workspace_path)
    except ValueError as exc:
        return CalibrationResolution(Path(dataset_path), CalibrationSource.NONE,
                                     problem=f"cannot resolve its calibration: {exc}")


# Why a calibration that loads is left out of a dataset's export (see _applies_calibration).
CALIBRATION_UNUSED = "no requested transform needs it and it cannot project labels between the channels"


def _transforms_need_calibration(params: TransformParams, channels: Sequence[str]) -> bool:
    """Whether a requested transform needs a calibration: undistortion, or FOV alignment (both channels)."""
    return params.undistort or (len(channels) == 2 and params.align_fov)


def _applies_calibration(calib: LoadedCalibration, params: TransformParams, channels: Sequence[str]) -> bool:
    """Whether the export uses ``calib``: a requested transform needs it, or it projects the
    labels between the channels (label_pipeline, through the alignment homography)."""
    return _transforms_need_calibration(params, channels) or maps_between_channels(calib)


def calibration_shortfall(
    resolution: CalibrationResolution,
    params: TransformParams,
    channels: Sequence[str],
) -> Optional[str]:
    """Why the requested transforms cannot run with this calibration, or None when they can.

    Undistortion needs the intrinsic calibration, and FOV alignment (both channels) the
    intrinsic and the extrinsic. A broken resolution gives ``calibration: <problem>``; a
    calibration that is just missing gives a short reason. When no requested transform needs
    a calibration, the result is None whatever the resolution is.
    """
    if not _transforms_need_calibration(params, channels):
        return None
    aligned = len(channels) == 2 and params.align_fov
    if resolution.broken:
        return f"calibration: {resolution.problem}"
    if resolution.intrinsic is None:
        return "no intrinsic calibration (needed for " + ("FOV alignment)" if aligned else "undistortion)")
    if aligned and resolution.extrinsic is None:
        return "no extrinsic calibration (needed for FOV alignment)"
    return None


def run_export(
    request: ExportRequest,
    *,
    progress: Optional[ProgressCB] = None,
    cancelled: Optional[CancelCB] = None,
) -> ExportResult:
    """Execute an export request. Synchronous; suitable for a worker thread.

    Raises ExportFolderError (nothing written) when the output folder cannot take the export
    (export_folder, ExportRequest.replace_previous), and ExportError when its
    ``.export_in_progress.yaml`` or its ``.export_info.yaml`` cannot be written. The marker
    stays when the export stops before its ``.export_info.yaml``, so the folder it leaves can
    be replaced.
    """
    output_root = _prepare_output_root(request)
    result = ExportResult(output_root=output_root)

    total_datasets = len(request.datasets)
    sources = [_open_dataset(plan.dataset_path) for plan in request.datasets]
    total_image_units = _count_total_image_units(sources, request.channels)

    images_done = 0
    # Content of every calibration applied, keyed by _calibration_key (export_info provenance).
    calibrations: Dict[str, Dict[str, Any]] = {}

    for ds_idx, (plan, source) in enumerate(zip(request.datasets, sources)):
        if cancelled and cancelled():
            result.cancelled = True
            break

        report = DatasetReport(relative_path=str(plan.relative_path))
        result.datasets.append(report)

        if progress:
            progress(
                f"[{ds_idx + 1}/{total_datasets}] {plan.relative_path}",
                images_done,
                total_image_units,
            )

        try:
            resolution = resolve_export_calibration(plan.dataset_path, request.workspace_path)
            report.calibration = resolution.record()
            if source.error is not None:
                report.error = source.error
                continue
            report.label_schema = _label_schema_record(plan.dataset_path)
            shortfall = calibration_shortfall(resolution, request.params, request.channels)
            if shortfall is not None:
                if resolution.broken:
                    report.error = shortfall
                else:
                    report.skipped_no_calibration = True
                log_warning(f"Skipping {plan.relative_path}: {shortfall}", "EXPORT")
                continue
            loader = source.loader
            report.skipped_marked_for_deletion = source.marked

            # The calibration is applied only when the export uses it (_applies_calibration), and
            # then the images must be the size it was solved for. Otherwise the dataset is
            # exported without it; a broken one reaches here only when no requested transform
            # needs it.
            calib: Optional[LoadedCalibration] = None
            square_size: Tuple[Optional[float], Optional[str]] = (None, None)
            not_applied: Optional[str] = resolution.problem if resolution.broken else None
            if not resolution.broken and (resolution.intrinsic is not None or resolution.extrinsic is not None):
                try:
                    loaded = load_calibration(resolution)
                except CalibrationReadError as exc:
                    report.error = f"calibration: {exc}"
                    continue
                if _applies_calibration(loaded, request.params, request.channels):
                    mismatch = _first_size_mismatch(loader, source.bases, loaded)
                    if mismatch is not None:
                        report.error = f"calibration: {mismatch}"
                        log_warning(f"Skipping {plan.relative_path}: {mismatch}", "EXPORT")
                        continue
                    try:
                        square_size = effective_square_size_mm(loaded)
                    except CalibrationReadError as exc:
                        report.error = f"calibration: {exc}"
                        continue
                    calib = loaded
                else:
                    not_applied = CALIBRATION_UNUSED
            report.calibration_not_applied = not_applied
            if not_applied is not None:
                log_warning(f"{plan.relative_path}: exported without calibration: {not_applied}", "EXPORT")

            # Per-dataset parallax: the dataset's own square size turns the reference depth
            # into its calibration's units, even when the dataset was never opened in the GUI.
            ds_params = _resolve_per_dataset_params(request.params, calib, square_size[0])
            if calib is not None and export_projection(calib, ds_params) is not None:
                report.parallax_depth_m = export_parallax_depth_m(ds_params)

            target_dir = output_root / plan.relative_path
            label_storage = LabelStorage(plan.dataset_path, loader=loader)

            # Pre-compute homography for the export_info provenance.
            export_homography = None
            do_align = (
                calib is not None
                and ds_params.align_fov
                and len(request.channels) == 2
            )
            if do_align:
                export_homography = compute_export_homography(
                    calib, ds_params, source_is_lwir=True
                )

            if calib is not None:
                calibrations.setdefault(
                    _calibration_key(resolution),
                    _calibration_entry(calib, export_homography, square_size),
                )

            for base in source.bases:
                if cancelled and cancelled():
                    result.cancelled = True
                    break

                stats = _process_base(
                    base=base,
                    loader=loader,
                    label_storage=label_storage,
                    target_dir=target_dir,
                    request=request,
                    params=ds_params,
                    calib=calib,
                    aligned_export=do_align,
                )
                report.images_lwir += stats.images_lwir
                report.images_visible += stats.images_visible
                report.labels_total += stats.labels
                report.label_errors += stats.label_errors
                report.image_errors += stats.image_errors

                images_done += stats.images_lwir + stats.images_visible
                if progress and (images_done % 5 == 0 or images_done == total_image_units):
                    progress(
                        f"[{ds_idx + 1}/{total_datasets}] {plan.relative_path}: {base}",
                        images_done,
                        total_image_units,
                    )

        except Exception as e:
            log_warning(f"Export failure on {plan.relative_path}: {e}", "EXPORT")
            report.error = str(e)

    # Aggregate totals.
    result.total_images = sum(r.images_lwir + r.images_visible for r in result.datasets)
    result.total_labels = sum(r.labels_total for r in result.datasets)

    _write_export_info(
        output_root,
        request,
        result,
        calibrations,
    )
    try:
        (output_root / EXPORT_IN_PROGRESS_FILENAME).unlink()
    except OSError as exc:  # the export is complete: the folder is only shown as incomplete
        log_warning(f"{output_root}/{EXPORT_IN_PROGRESS_FILENAME} could not be removed: {exc}", "EXPORT")

    if progress:
        progress("Export complete", total_image_units, total_image_units)
    log_info(
        f"Export finished: {result.total_images} images, {result.total_labels} labels "
        f"to {output_root}",
        "EXPORT",
    )
    return result


def _label_schema_record(dataset_path: Path) -> Optional[Dict[str, Any]]:
    """Record of the label schema the dataset's labels follow, as provenance records it for
    autolabel runs (LabelConfig.record()); None when no schema applies.

    The schema is the one resolve_labels_config finds from the dataset folder (its
    ``labels_config.yaml``, else the repository default), not a labels YAML chosen in the
    GUI.

    Raises:
        ValueError: the schema cannot be read (LabelConfig.from_yaml's message): the
            dataset's labels cannot be exported against it, so the dataset is not exported.
    """
    path = resolve_labels_config(dataset_path)
    return None if path is None else LabelConfig.from_yaml(path).record()


# ── per-base processing ──────────────────────────────────────────────────


@dataclass
class _PerBaseStats:
    images_lwir: int = 0
    images_visible: int = 0
    labels: int = 0
    image_errors: int = 0
    # Label files that could not be read: one count each, whichever channel read them
    unreadable_label_files: Set[Path] = field(default_factory=set)
    # Labels that could not be written or brought onto an exported image
    labels_lost: int = 0

    @property
    def label_errors(self) -> int:
        return len(self.unreadable_label_files) + self.labels_lost


@dataclass
class _BaseImages:
    """The images of one base, every channel read once (the one not exported too: its labels
    are projected onto the exported one, with its size)."""
    paths: Dict[str, Optional[Path]]                        # None: the channel has no image
    images: Dict[str, Optional[Any]]                        # None: no image, or it cannot be read
    native_sizes: Dict[str, Optional[Tuple[int, int]]]


def _read_native(path: Path) -> Optional[Any]:
    """Decode an image to export as it is stored, or None when it cannot be decoded.

    cv2.IMREAD_UNCHANGED keeps the bit depth (16-bit LWIR) and the channels (gray, alpha) that
    DatasetLoader.read_image, which decodes for analysis, turns into 8-bit BGR or gray. Like
    it, IMREAD_UNCHANGED ignores the EXIF orientation, so pixel coordinates match the labels.
    """
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)


def _read_base(loader: DatasetLoader, base: str, calib: Optional[LoadedCalibration]) -> _BaseImages:
    """Read the images of ``base``; an image that cannot be read is logged.

    The size of a channel whose image is missing or cannot be read is the one the calibration
    was solved for (the only size it applies to), so the labels of that channel are still
    projected; None without a calibration for it.
    """
    paths: Dict[str, Optional[Path]] = {}
    images: Dict[str, Optional[Any]] = {}
    sizes: Dict[str, Optional[Tuple[int, int]]] = {}
    for channel in CHANNEL_DIR_NAMES:
        path = loader.get_image_path(base, channel)
        image = _read_native(path) if path is not None else None
        if path is not None and image is None:
            log_error(f"{path}: cannot be read", "EXPORT")
        paths[channel], images[channel] = path, image
        calibrated = calib.image_size.get(channel) if calib is not None else None
        sizes[channel] = ((image.shape[1], image.shape[0]) if image is not None
                          else tuple(calibrated) if calibrated is not None else None)
    return _BaseImages(paths, images, sizes)


def _process_base(
    *,
    base: str,
    loader: DatasetLoader,
    label_storage: LabelStorage,
    target_dir: Path,
    request: ExportRequest,
    params: TransformParams,
    calib: Optional[LoadedCalibration],
    aligned_export: bool = False,
) -> _PerBaseStats:
    """Export one image-pair base across the requested channels.

    When ``aligned_export`` is True (both channels + ``align_fov``), the pair is cropped to
    its max overlap and resized (transform_aligned_pair), so both outputs share the same
    scene area at the same size. Otherwise each requested channel is processed
    independently (undistort only).

    Every image of a requested channel that is not exported counts in ``image_errors`` and is
    logged: it cannot be read, a requested transform cannot be applied to it
    (ExportImageError), or its file cannot be written. With alignment, or when an image is
    not the calibrated size, that is the whole pair, and an aligned pair whose other image is
    missing or unreadable is not exported either.
    """
    stats = _PerBaseStats()
    pair = _read_base(loader, base, calib)
    # The requested channels that have an image file: what this base should export.
    present = [channel for channel in request.channels if pair.paths[channel] is not None]

    def _not_exported(channels: Sequence[str], reason: str) -> None:
        log_error(f"{target_dir / base}: {', '.join(channels)} not exported: {reason}", "EXPORT")
        stats.image_errors += len(channels)

    def _export(channel: str, image: Any, output_size: Tuple[int, int],
                crop: Tuple[int, int, int, int]) -> None:
        source = pair.paths[channel]
        assert source is not None
        image_file = _write_image(target_dir, base, channel, image, source.suffix)
        if image_file is None:
            stats.image_errors += 1
            return
        if channel == "lwir":
            stats.images_lwir += 1
        else:
            stats.images_visible += 1
        _write_labels(stats, target_dir=target_dir, base=base, channel=channel, image_file=image_file,
                      params=params, calib=calib, output_size=output_size, native_sizes=pair.native_sizes,
                      label_storage=label_storage, own_crop=crop)

    # The calibration applies only to images of the size it was solved for. Every image read is
    # checked, the channel not requested too: it is read to project its labels onto the
    # exported channel through the same calibration, so a wrong size there fails the pair.
    if calib is not None:
        try:
            _check_native_sizes(pair.native_sizes, calib)
        except ExportImageError as exc:
            _not_exported(present, str(exc))
            return stats

    # ── Aligned pair path ───────────────────────────────────────────────
    if aligned_export and calib is not None:
        missing = [f"the {channel} image is missing" if pair.paths[channel] is None
                   else f"the {channel} image cannot be read"
                   for channel in CHANNEL_DIR_NAMES if pair.images[channel] is None]
        if missing:
            _not_exported(present, "; ".join(missing))
            return stats
        try:
            aligned = transform_aligned_pair(
                pair.images["lwir"],
                pair.images["visible"],
                calib=calib,
                params=params,
                keep_lwir="lwir" in request.channels,
                keep_vis="visible" in request.channels,
            )
        except ExportImageError as exc:
            _not_exported(present, str(exc))
            return stats
        # Each channel's labels follow its own crop of the pair (the other channel's
        # labels are projected to this channel's frame first).
        outputs = {"lwir": (aligned.lwir_image, aligned.lwir_crop_in_native),
                   "visible": (aligned.vis_image, aligned.vis_crop_in_native)}
        for channel in request.channels:
            image, crop = outputs[channel]
            _export(channel, image, aligned.output_size, crop)
        return stats

    # ── Per-channel path (single channel, or alignment off) ────────────
    for channel in present:
        image = pair.images[channel]
        if image is None:
            _not_exported([channel], "the image cannot be read")
            continue
        try:
            single = transform_image_single(image, channel=channel, calib=calib, params=params)
        except ExportImageError as exc:
            _not_exported([channel], str(exc))
            continue
        _export(channel, single.image, single.output_size, single.crop_in_native)
    return stats


def _write_image(target_dir: Path, base: str, channel: str, image: Any, suffix: str) -> Optional[str]:
    """Write one exported image as ``<channel>/<base><suffix>``; return that path relative to
    *target_dir*, or None (logged) when it cannot be written. A file the failed write left is
    removed, so the export holds no partial image."""
    relative = Path(channel) / f"{base}{suffix}"
    out_path = target_dir / relative
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if cv2.imwrite(str(out_path), image):
        return relative.as_posix()
    log_error(f"{out_path}: cannot be written", "EXPORT")
    try:
        out_path.unlink(missing_ok=True)
    except OSError as exc:
        log_error(f"{out_path}: the failed write left a file that cannot be removed: {exc}", "EXPORT")
    return None


def _write_labels(
    stats: _PerBaseStats,
    *,
    target_dir: Path,
    base: str,
    channel: str,
    image_file: str,
    params: TransformParams,
    calib: Optional[LoadedCalibration],
    output_size: Tuple[int, int],
    native_sizes: Dict[str, Optional[Tuple[int, int]]],
    label_storage: LabelStorage,
    own_crop: Optional[Tuple[int, int, int, int]],
) -> None:
    """Build and save the union label YAML for one exported channel.

    *image_file* is the exported image, relative to *target_dir* (as written). Adds the
    number of annotations written to ``stats.labels``. Nothing is lost silently, each case is
    logged and counted: when a label file of the image cannot be read, the image keeps no
    labels and the file goes to ``stats.unreadable_label_files``; a label that cannot be
    brought onto the image (label_pipeline's ``lost``) and the labels of a file that cannot
    be written go to ``stats.labels_lost``.
    """
    source = other_channel(channel)
    try:
        own = label_storage.load(channel, base)
        other = label_storage.load(source, base)
    except LabelFileError as exc:
        log_error(f"Labels of {channel}/{base} not exported: {exc}", "EXPORT")
        stats.unreadable_label_files.add(exc.path)
        return

    lost: List[str] = []
    labels_obj = build_exported_labels(
        target_channel=channel,
        target_image_file=image_file,
        target_image_size=output_size,
        own_native_size=native_sizes[channel],
        other_native_size=native_sizes[source],
        own_labels=own,
        other_labels=other,
        calib=calib,
        params=params,
        own_crop_in_native=own_crop,
        lost=lost,
    )
    if lost:
        log_error(f"{target_dir / image_file}: {len(lost)} label(s) not exported: {'; '.join(lost)}", "EXPORT")
        stats.labels_lost += len(lost)
    if not labels_obj.annotations:
        return
    label_path = target_dir / get_config().labels_dir / channel / f"{base}.yaml"
    label_path.parent.mkdir(parents=True, exist_ok=True)
    if not save_yaml(label_path, export_label_dict(labels_obj), sort_keys=False):
        log_error(f"{label_path}: cannot be written; its {len(labels_obj.annotations)} label(s) are not "
                  "in the export", "EXPORT")
        stats.labels_lost += len(labels_obj.annotations)
        return
    stats.labels += len(labels_obj.annotations)


# ── calibration / marks / output prep ────────────────────────────────────


def _check_native_sizes(
    native_sizes: Dict[str, Optional[Tuple[int, int]]],
    calib: LoadedCalibration,
) -> None:
    """Raise ExportImageError when an image read is not the size its channel was calibrated for."""
    for channel, size in native_sizes.items():
        if size is None:
            continue
        mismatch = calibration_size_mismatch(calib, channel, size)
        if mismatch is not None:
            raise ExportImageError(mismatch)


def _first_size_mismatch(
    loader: DatasetLoader,
    bases: Sequence[str],
    calib: LoadedCalibration,
) -> Optional[str]:
    """Why the dataset's images cannot take the calibration, judged on its first pair, or None.

    A dataset whose images are not the calibrated size is an error as a whole, before any
    image is written; a later pair of another size fails on its own (_process_base).
    """
    if not bases:
        return None
    sizes = {channel: loader.image_size(bases[0], channel) for channel in calib.image_size}
    try:
        _check_native_sizes(sizes, calib)
    except ExportImageError as exc:
        return str(exc)
    return None


def _resolve_per_dataset_params(
    base_params: TransformParams,
    calib: Optional[LoadedCalibration],
    square_size_mm: Optional[float],
) -> TransformParams:
    """Return a per-dataset copy of ``base_params`` with the dataset's square size.

    The dialog only carries the user's intent (parallax checkbox on/off); mapping through
    the plane at the reference depth needs each dataset's calibration in metres, so its
    effective square size is filled in here and the export is correct without the user
    having to open the dataset. The GUI's fine-tuning (Shift+WASD) is not used.
    """
    if not base_params.parallax or calib is None or not square_size_mm:
        return base_params
    return replace(base_params, square_size_mm=float(square_size_mm))


def _calibration_key(resolution: CalibrationResolution) -> str:
    """Key of a calibration in export_info's ``calibrations`` map: its files' sha256."""
    return "+".join(ref.sha256 if ref is not None else "none"
                    for ref in (resolution.intrinsic, resolution.extrinsic))


def _calibration_entry(
    calib: LoadedCalibration,
    homography: Optional[Any],
    square_size: Tuple[Optional[float], Optional[str]],
) -> Dict[str, Any]:
    """The content of an applied calibration, as export_info's ``calibrations`` map keeps it."""
    entry: Dict[str, Any] = {
        channel: _serialize_matrix(matrix) for channel, matrix in sorted(calib.matrices.items())
    }
    entry["extrinsic"] = _serialize_extrinsic(calib.extrinsic) if calib.extrinsic is not None else None
    entry["square_size_mm"] = square_size[0]
    entry["square_size_origin"] = square_size[1]
    entry["homography_export"] = (
        [[float(homography[i, j]) for j in range(3)] for i in range(3)]
        if homography is not None else None
    )
    return entry


def _load_marked_bases(dataset_path: Path) -> Set[str]:
    """Return the set of bases marked for deletion in .image_labels.yaml.

    Raises YamlReadError when the file exists but cannot be read, or its marks are not a mapping.
    """
    path = dataset_path / get_config().dataset_cache_filename
    try:
        data = load_yaml(path, strict=True)
    except FileNotFoundError:
        return set()
    marks = data.get("marks") or {}
    if not isinstance(marks, dict):
        raise YamlReadError(path, ValueError(f"marks is a {type(marks).__name__}, not a mapping"))
    return set(str(k) for k in marks.keys())


@dataclass
class _DatasetSource:
    """A dataset to export, read once: its loader, the bases to export, or why it cannot be."""
    loader: Optional[DatasetLoader]
    bases: List[str] = field(default_factory=list)  # image bases not marked for deletion
    marked: int = 0                                  # bases left out as marked for deletion
    error: Optional[str] = None


def _open_dataset(dataset_path: Path) -> _DatasetSource:
    """Load a dataset's image list and its marks (strictly: a corrupt cache file is an error)."""
    loader = DatasetLoader(str(dataset_path))
    if not loader.load_dataset():
        return _DatasetSource(loader=None, error="no images found")
    try:
        marked = _load_marked_bases(dataset_path)
    except YamlReadError as exc:
        return _DatasetSource(loader=None, error=str(exc))
    bases = [base for base in loader.image_bases if base not in marked]
    return _DatasetSource(loader=loader, bases=bases, marked=len(loader.image_bases) - len(bases))


@dataclass(frozen=True)
class ExportFolder:
    """Where an export goes and what is there already (export_folder)."""
    path: Path
    # The .export_info.yaml of the earlier export of this app the folder holds; None when it
    # holds none (a new or empty folder, or an export that stopped before the end).
    previous: Optional[Dict[str, Any]] = None
    # The .export_in_progress.yaml of an export of this app that stopped before writing its
    # .export_info.yaml (failed, cancelled by an error, killed); None when there is none.
    in_progress: Optional[Dict[str, Any]] = None

    @property
    def holds_export(self) -> bool:
        """Whether the folder holds an earlier export of this app, complete or not."""
        return self.previous is not None or self.in_progress is not None

    def dataset_paths(self) -> List[str]:
        """The dataset folders (relative paths) the earlier export wrote: those its
        .export_info.yaml and its .export_in_progress.yaml list, each once."""
        paths: Dict[str, None] = {}
        for record in (self.previous, self.in_progress):
            for entry in (record or {}).get("datasets", []):
                paths[entry["path"]] = None
        return list(paths)


def export_folder(output_dir: Path, workspace_path: Path) -> ExportFolder:
    """The folder an export of ``workspace_path`` goes to, ``<output_dir>/<workspace>_export``,
    and the earlier export it holds, if any: the one rule for the dialog and the backend.

    A folder that does not exist or is empty takes the export. One that holds files takes it
    only when it is an earlier export of this app: its ``.export_info.yaml`` (a complete
    export) or its ``.export_in_progress.yaml`` (one that stopped before the end), or both,
    read and list their datasets. Raises ExportFolderError otherwise (nothing there is touched).
    """
    name = f"{workspace_path.name}_export" if workspace_path.name else "export"
    target = Path(output_dir) / name
    if not target.exists():
        return ExportFolder(target)
    if not target.is_dir():
        raise ExportFolderError(f"{target} exists and is not a folder")
    if not any(target.iterdir()):
        return ExportFolder(target)
    records = {filename: _read_export_record(target, filename)
               for filename in (EXPORT_INFO_FILENAME, EXPORT_IN_PROGRESS_FILENAME)}
    if all(record is None for record in records.values()):
        raise ExportFolderError(f"{target} is not empty and holds no earlier export of this app "
                                f"(no {EXPORT_INFO_FILENAME}): choose another output folder")
    return ExportFolder(target, records[EXPORT_INFO_FILENAME], records[EXPORT_IN_PROGRESS_FILENAME])


def _read_export_record(folder: Path, filename: str) -> Optional[Dict[str, Any]]:
    """An export's record in ``folder`` (.export_info.yaml or .export_in_progress.yaml); None
    when it is not there. Raises ExportFolderError when it cannot be read or does not list
    the datasets of its export."""
    path = folder / filename
    if not path.is_file():
        return None
    try:
        record = load_yaml(path, strict=True)
    except (OSError, YamlReadError) as exc:
        raise ExportFolderError(f"{folder} holds an earlier export whose {filename} cannot be "
                                f"read ({exc}): choose another output folder") from exc
    datasets = record.get("datasets")
    if not isinstance(datasets, list) or not all(
            isinstance(entry, dict) and isinstance(entry.get("path"), str) for entry in datasets):
        raise ExportFolderError(f"{folder}/{filename} does not list the datasets of its export: "
                                "choose another output folder")
    return record


def _prepare_output_root(request: ExportRequest) -> Path:
    """Make the export folder ready (export_folder): replace the earlier export it holds when
    ``request.replace_previous`` says so (ExportFolderError otherwise), and write the export's
    ``.export_in_progress.yaml`` before any output.

    The marker is written right after the earlier outputs are deleted, and only then is the
    earlier .export_info.yaml removed: at every moment a record lists every dataset with
    outputs in the folder, so an export stopped at any point (its removal of the earlier one
    included) leaves a folder that can be replaced.
    """
    folder = export_folder(request.output_dir, request.workspace_path)
    if folder.holds_export:
        if not request.replace_previous:
            raise ExportFolderError(f"{folder.path} holds an earlier export; it is replaced only on request")
        _remove_previous_outputs(folder)
    folder.path.mkdir(parents=True, exist_ok=True)
    marker = folder.path / EXPORT_IN_PROGRESS_FILENAME
    if not save_yaml(marker, {"generated": stamp(request.origin),
                              "datasets": [{"path": str(plan.relative_path)} for plan in request.datasets]},
                     sort_keys=False):
        raise ExportError(f"{marker} could not be written: nothing was exported")
    if folder.previous is not None:
        try:
            (folder.path / EXPORT_INFO_FILENAME).unlink()
        except OSError as exc:
            raise ExportFolderError(f"the earlier export in {folder.path} could not be removed: {exc}") from exc
    return folder.path


def _remove_previous_outputs(folder: ExportFolder) -> None:
    """Delete the outputs of the earlier export in ``folder``: for each dataset its records
    list (ExportFolder.dataset_paths), the images under ``<dataset>/<channel>/`` and the
    label files under ``<dataset>/labels/<channel>/``, and the folders that leaves empty. Any
    other file stays, and so do its records, which _prepare_output_root replaces afterwards.

    Every folder is checked before anything is deleted: one that lies outside the export
    folder (a ``..`` path, a symbolic link) raises ExportFolderError. A file that cannot be
    deleted stops the removal where it is and raises ExportFolderError too.
    """
    root = folder.path.resolve()
    labels_dir = get_config().labels_dir
    outputs: List[Tuple[Path, Tuple[str, ...]]] = []
    for path in folder.dataset_paths():
        dataset_dir = folder.path / path
        for channel in CHANNEL_DIR_NAMES:
            outputs.append((dataset_dir / channel, IMAGE_EXTS))
            outputs.append((dataset_dir / labels_dir / channel, (".yaml",)))
    for directory, _ in outputs:
        resolved = directory.resolve()
        if directory.is_symlink() or (resolved != root and root not in resolved.parents):
            raise ExportFolderError(f"The earlier export in {folder.path} names {directory}, outside the "
                                    "export: nothing was deleted; choose another output folder")

    try:
        for directory, suffixes in outputs:
            if not directory.is_dir():
                continue
            for current, _dirs, files in os.walk(directory, topdown=False):
                for name in files:
                    if os.path.splitext(name)[1].lower() in suffixes:
                        os.unlink(os.path.join(current, name))
                if not os.listdir(current):
                    os.rmdir(current)
            # The folders above it (labels/, the dataset's, its collection's) when left empty
            parent = directory.parent
            while parent.resolve() != root and parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()
                parent = parent.parent
    except OSError as exc:
        raise ExportFolderError(f"the earlier export in {folder.path} could not be removed: {exc}") from exc
    log_info(f"Removed the outputs of the earlier export in {folder.path}", "EXPORT")


def _count_total_image_units(sources: Sequence[_DatasetSource], channels: Sequence[str]) -> int:
    """Approximate total image-write units for progress (for the bar denominator)."""
    return max(sum(len(source.bases) for source in sources) * len(channels), 1)


# ── export_info.yaml ─────────────────────────────────────────────────────


def _write_export_info(
    output_root: Path,
    request: ExportRequest,
    result: ExportResult,
    calibrations: Dict[str, Dict[str, Any]],
) -> None:
    """Write provenance + per-dataset stats + calibration to ``.export_info.yaml``; raises
    ExportError when it cannot be written.

    ``generated`` is the export's provenance stamp (common.provenance.stamp). Each dataset
    entry carries its ``calibration`` record and its ``label_schema``; ``calibrations``
    maps the key of each calibration applied (_calibration_key) to its content
    (_calibration_entry).
    """
    info: Dict[str, Any] = {
        "version": 3,
        "generated": stamp(request.origin),
        "tool": "multispectral_check",
        "source_workspace": str(request.workspace_path),
        "parameters": {
            "channels": list(request.channels),
            "transforms": {
                "undistort": bool(request.params.undistort),
                "fov_alignment": bool(request.params.align_fov),
                "parallax": bool(request.params.parallax),
            },
            "resolution_mode": request.params.resolution_mode,
            # The applied parallax is per dataset (see each entry under "datasets").
            "label_sources": list(LABEL_SOURCES),
        },
        "totals": {
            "datasets": len(result.datasets),
            "images": result.total_images,
            "labels": result.total_labels,
        },
        "datasets": [
            {
                "path": r.relative_path,
                "images_lwir": r.images_lwir,
                "images_visible": r.images_visible,
                "labels_total": r.labels_total,
                "skipped_no_calibration": r.skipped_no_calibration,
                "skipped_marked_for_deletion": r.skipped_marked_for_deletion,
                "label_errors": r.label_errors,
                "image_errors": r.image_errors,
                "parallax_depth_m": r.parallax_depth_m,
                "error": r.error,
                "calibration": r.calibration,
                "calibration_not_applied": r.calibration_not_applied,
                "label_schema": r.label_schema,
            }
            for r in result.datasets
        ],
        "calibrations": calibrations,
        "cancelled": bool(result.cancelled),
    }

    path = output_root / EXPORT_INFO_FILENAME
    if not save_yaml(path, info, sort_keys=False):
        raise ExportError(f"{path} could not be written: the export has no record of its parameters, "
                          "calibration and errors")
    log_debug(f"Wrote export_info to {path}", "EXPORT")


def _serialize_matrix(matrix: Dict[str, Any]) -> Dict[str, Any]:
    """Slim, YAML-friendly view of a calibration matrix."""
    out: Dict[str, Any] = {}
    if "image_size" in matrix:
        out["image_size"] = list(matrix["image_size"])
    K = matrix.get("camera_matrix")
    if K is not None:
        out["camera_matrix"] = K
    D = matrix.get("distortion")
    if D is not None:
        out["distortion"] = D
    return out


def _serialize_extrinsic(ext: Dict[str, Any]) -> Dict[str, Any]:
    return {"rotation": ext["rotation"], "translation": ext["translation"]}


__all__ = [
    "DatasetExportPlan",
    "EXPORT_INFO_FILENAME",
    "EXPORT_IN_PROGRESS_FILENAME",
    "ExportError",
    "ExportFolder",
    "ExportFolderError",
    "ExportRequest",
    "ExportResult",
    "DatasetReport",
    "calibration_shortfall",
    "export_folder",
    "resolve_export_calibration",
    "run_export",
]
