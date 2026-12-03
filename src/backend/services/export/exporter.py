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

The orchestrator is GUI-agnostic: progress is reported via a callback
and cancellation is checked via another callback, so it can be driven
from a worker thread or a script.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2

from backend.dataset_layout import CHANNEL_DIR_NAMES
from backend.dataset_loader import DatasetLoader
from backend.services.calibration.calibration_resolver import (
    CalibrationReadError,
    CalibrationResolution,
    CalibrationSource,
    LoadedCalibration,
    effective_square_size_mm,
    load_calibration,
    resolve_calibration,
)
from backend.services.export.image_pipeline import (
    ExportImageError,
    TransformParams,
    calibration_size_mismatch,
    compute_export_homography,
    maps_between_channels,
    transform_aligned_pair,
    transform_image_single,
)
from backend.services.export.label_pipeline import build_exported_labels, export_label_dict
from backend.services.labels.label_storage import LabelFileError, LabelStorage
from backend.services.labels.label_types import LABEL_SOURCES, LabelConfig, resolve_labels_config
from backend.utils.stereo_alignment import compute_auto_parallax
from common.log_utils import log_debug, log_error, log_info, log_warning
from common.provenance import ORIGIN_GUI, stamp
from common.yaml_utils import YamlReadError, load_yaml, save_yaml
from config import get_config

ProgressCB = Callable[[str, int, int], None]   # message, current, total
CancelCB = Callable[[], bool]                  # returns True if user cancelled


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


@dataclass
class DatasetReport:
    """Per-dataset stats included in the .export_info.yaml."""
    relative_path: str
    images_lwir: int = 0
    images_visible: int = 0
    labels_total: int = 0
    skipped_no_calibration: bool = False
    skipped_marked_for_deletion: int = 0
    # Label files that could not be read: their image is exported without labels
    label_errors: int = 0
    # Images (one per channel) not exported because a requested transform could not be
    # applied to them (calibration lacking, size not the calibrated one, undistortion failed)
    image_errors: int = 0
    error: Optional[str] = None
    # Parallax actually applied to this dataset (auto-computed from its calibration);
    # None when parallax correction was off or could not be computed.
    parallax_h_px: Optional[float] = None
    parallax_v_px: Optional[float] = None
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
    """Execute an export request. Synchronous; suitable for a worker thread."""
    output_root = _prepare_output_root(request.output_dir, request.workspace_path)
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

            # Per-dataset parallax: auto-compute from this dataset's calibration so the
            # export is correct even when the dataset was never opened in the GUI.
            ds_params = _resolve_per_dataset_params(request.params, calib, square_size[0])
            if ds_params.parallax and ds_params is not request.params:
                report.parallax_h_px = float(ds_params.parallax_h)
                report.parallax_v_px = float(ds_params.parallax_v)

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
                report.label_errors += len(stats.unreadable_label_files)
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
    unreadable_label_files: Set[Path] = field(default_factory=set)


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

    When ``aligned_export`` is True (both channels + ``align_fov``),
    runs the pair-wise affine crop+resize pipeline so both outputs share
    the same scene area at the same size. Otherwise each requested
    channel is processed independently (undistort only).

    An image the requested transforms cannot be applied to (ExportImageError)
    is not written and counts in ``image_errors``; with alignment, or when an
    image is not the calibrated size, that is the whole pair.
    """
    stats = _PerBaseStats()
    both_channels = len(request.channels) == 2

    # Always read both channels' images if available — we need both
    # native sizes to project labels even when only one channel is being
    # exported.
    images: Dict[str, Optional[Any]] = {channel: None for channel in CHANNEL_DIR_NAMES}
    native_sizes: Dict[str, Optional[Tuple[int, int]]] = {channel: None for channel in CHANNEL_DIR_NAMES}
    for channel in CHANNEL_DIR_NAMES:
        path = loader.get_image_path(base, channel)
        if path is None:
            continue
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            log_warning(f"Failed to read {path}", "EXPORT")
            continue
        images[channel] = img
        native_sizes[channel] = (img.shape[1], img.shape[0])

    # Decide which channels actually get written to disk.
    write_lwir = "lwir" in request.channels
    write_vis = "visible" in request.channels

    def _pair_failed(exc: ExportImageError) -> _PerBaseStats:
        log_error(f"{target_dir / base}: pair not exported: {exc}", "EXPORT")
        stats.image_errors += sum(1 for channel in request.channels if images[channel] is not None)
        return stats

    # The calibration applies only to images of the size it was solved for. Every image read is
    # checked, the channel not requested too: it is read to project its labels onto the
    # exported channel through the same calibration, so a wrong size there fails the pair.
    if calib is not None:
        try:
            _check_native_sizes(native_sizes, calib)
        except ExportImageError as exc:
            return _pair_failed(exc)

    # ── Aligned pair path ───────────────────────────────────────────────
    if aligned_export and calib is not None:
        try:
            aligned = transform_aligned_pair(
                images.get("lwir"),
                images.get("visible"),
                calib=calib,
                params=params,
                keep_lwir=write_lwir,
                keep_vis=write_vis,
            )
        except ExportImageError as exc:
            return _pair_failed(exc)
        if aligned is None:
            log_warning(f"[{base}] aligned-pair transform produced no output", "EXPORT")
            return stats

        written: Dict[str, str] = {}
        if write_lwir and aligned.lwir_image is not None:
            image_file = _write_image(target_dir, loader, base, "lwir", aligned.lwir_image)
            if image_file is not None:
                written["lwir"] = image_file
                stats.images_lwir += 1
        if write_vis and aligned.vis_image is not None:
            image_file = _write_image(target_dir, loader, base, "visible", aligned.vis_image)
            if image_file is not None:
                written["visible"] = image_file
                stats.images_visible += 1

        # Labels: each exported channel uses its own affine crop; the
        # other channel's labels are projected via H to this channel's
        # native frame, then the same affine crop is applied. A channel
        # whose image was not written gets no labels.
        for channel in request.channels:
            if channel not in written:
                continue
            own_crop = (
                aligned.lwir_crop_in_native
                if channel == "lwir"
                else aligned.vis_crop_in_native
            )
            other_crop = (
                aligned.vis_crop_in_native
                if channel == "lwir"
                else aligned.lwir_crop_in_native
            )
            _write_labels(
                stats,
                target_dir=target_dir,
                base=base,
                channel=channel,
                image_file=written[channel],
                params=params,
                calib=calib,
                output_size=aligned.output_size,
                native_sizes=native_sizes,
                label_storage=label_storage,
                both_channels=both_channels,
                own_crop=own_crop,
                other_crop=other_crop,
            )
        return stats

    # ── Per-channel path (single channel, or alignment off) ────────────
    for channel in request.channels:
        img = images.get(channel)
        if img is None:
            continue
        try:
            single = transform_image_single(
                img,
                channel=channel,
                calib=calib,
                params=params,
            )
        except ExportImageError as exc:
            log_error(f"{target_dir / channel / base}: not exported: {exc}", "EXPORT")
            stats.image_errors += 1
            continue
        image_file = _write_image(target_dir, loader, base, channel, single.image)
        if image_file is None:
            continue
        if channel == "lwir":
            stats.images_lwir += 1
        else:
            stats.images_visible += 1

        _write_labels(
            stats,
            target_dir=target_dir,
            base=base,
            channel=channel,
            image_file=image_file,
            params=params,
            calib=calib,
            output_size=single.output_size,
            native_sizes=native_sizes,
            label_storage=label_storage,
            both_channels=both_channels,
            own_crop=None,
            other_crop=None,
        )

    return stats


def _write_image(
    target_dir: Path,
    loader: DatasetLoader,
    base: str,
    channel: str,
    image: Any,
) -> Optional[str]:
    """Write one exported image; return its path relative to *target_dir*, None on failure."""
    relative = Path(channel) / f"{base}{_extension_for(loader, base, channel)}"
    out_path = target_dir / relative
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), image):
        log_warning(f"cv2.imwrite failed: {out_path}", "EXPORT")
        return None
    return relative.as_posix()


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
    both_channels: bool,
    own_crop: Optional[Tuple[int, int, int, int]],
    other_crop: Optional[Tuple[int, int, int, int]],
) -> None:
    """Build and save the union label YAML for one exported channel.

    *image_file* is the exported image, relative to *target_dir* (as written).
    Adds the number of annotations written to ``stats.labels``. When a label file
    of the image cannot be read, the image keeps no labels, the file is recorded
    in ``stats.unreadable_label_files`` and the export goes on.
    """
    other_channel = "visible" if channel == "lwir" else "lwir"
    try:
        own = label_storage.load(channel, base)
        other = label_storage.load(other_channel, base)
    except LabelFileError as exc:
        log_error(f"Labels of {channel}/{base} not exported: {exc}", "EXPORT")
        stats.unreadable_label_files.add(exc.path)
        return

    labels_obj = build_exported_labels(
        target_channel=channel,
        target_image_file=image_file,
        target_image_size=output_size,
        own_native_size=native_sizes[channel],
        other_native_size=native_sizes[other_channel],
        own_labels=own,
        other_labels=other,
        calib=calib,
        params=params,
        both_channels_selected=both_channels,
        own_crop_in_native=own_crop,
        other_crop_in_native=other_crop,
    )
    if not labels_obj.annotations:
        return
    label_path = target_dir / get_config().labels_dir / channel / f"{base}.yaml"
    label_path.parent.mkdir(parents=True, exist_ok=True)
    save_yaml(label_path, export_label_dict(labels_obj), sort_keys=False)
    stats.labels += len(labels_obj.annotations)


def _extension_for(loader: DatasetLoader, base: str, channel: str) -> str:
    p = loader.get_image_path(base, channel)
    return p.suffix if p else ".png"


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
    """Return a per-dataset copy of ``base_params`` with parallax filled in.

    The dialog only carries the user's intent (parallax checkbox on/off);
    the actual pixel shift depends on each dataset's calibration. This
    auto-computes it from K_vis and T at the configured default depth,
    with the calibration's effective square size, so the export is correct
    without the user having to open the dataset.
    """
    if not base_params.parallax or calib is None or not square_size_mm:
        return base_params
    visible = calib.matrices.get("visible")
    if visible is None or calib.extrinsic is None:
        return base_params

    h, v = compute_auto_parallax(
        target_matrix=visible,
        translation=calib.extrinsic["translation"],
        square_size_mm=square_size_mm,
        depth_m=get_config().default_parallax_depth_m,
    )
    return replace(base_params, parallax_h=round(h, 1), parallax_v=round(v, 1))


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


def _prepare_output_root(output_dir: Path, workspace_path: Path) -> Path:
    """Create the root directory for the export under ``output_dir``."""
    name = f"{workspace_path.name}_export" if workspace_path.name else "export"
    target = output_dir / name
    target.mkdir(parents=True, exist_ok=True)
    return target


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
    """Write provenance + per-dataset stats + calibration to ``.export_info.yaml``.

    ``generated`` is the export's provenance stamp (common.provenance.stamp). Each dataset
    entry carries its ``calibration`` record and its ``label_schema``; ``calibrations``
    maps the key of each calibration applied (_calibration_key) to its content
    (_calibration_entry).
    """
    info: Dict[str, Any] = {
        "version": 2,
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
                "parallax_h_px": r.parallax_h_px,
                "parallax_v_px": r.parallax_v_px,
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

    save_yaml(output_root / ".export_info.yaml", info, sort_keys=False)
    log_debug(f"Wrote export_info to {output_root}/.export_info.yaml", "EXPORT")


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
    "ExportRequest",
    "ExportResult",
    "DatasetReport",
    "calibration_shortfall",
    "resolve_export_calibration",
    "run_export",
]
