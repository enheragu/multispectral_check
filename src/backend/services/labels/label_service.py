"""Label Service - the single entry point for labelling a dataset or collection.

One instance lives for the whole app session. It coordinates:
- LabelStorage: the label files, which hold only boxes a person validated
  (one storage per dataset; one per child in a collection)
- SuggestionStore: the detector suggestions waiting for review and the autolabel
  run registry (one per dataset, like the storages)
- DetectionModel: produces the suggestions (suggest, under an autolabel run)
- AttributeModel (optional): suggests attribute values of the boxes, the new
  suggestions' (suggest) and the existing labels' (suggest_label_attributes)

Every label change stamps its provenance (common.provenance): ``created`` on a new
label, ``modified`` on a change, and the file header. A suggestion becomes a label
through one transition (_promote, behind accept / accept_all / accept_edited), which
records the suggestion and its run in ``provenance.suggestion``.

The label summary of a dataset carries the review counts of its suggestions, so
accept, reject, clear_suggestions and end_run drop its cache (label writes already
do, in LabelStorage).

Follows DESIGN_PHILOSOPHY.md:
- Single source of truth (the label and suggestion files, through their stores)
- Pure backend (no Qt widgets)
- Pluggable detection models
- Lazy loading of heavy dependencies

Usage:
    service = LabelService()
    service.load_config(Path("config/labels_multispectral_dataset.yaml"))
    service.open(dataset_path, loader)          # or (collection_path, collection)

    # Detect on the visible channel under a run (the image is read through the source)
    run_id = service.begin_run(origin=ORIGIN_CLI, channel="visible", scope="all")
    service.suggest("image_001", "visible", run_id=run_id)
    service.end_run(run_id, images=1, errors=0, cancelled=False)

    # A person reviews: accepting writes a reviewed label at once
    suggestion = service.pending("image_001", "visible")[0]
    service.accept("image_001", "visible", suggestion.suggestion_id)
"""
from __future__ import annotations

import copy
import dataclasses
import uuid
from pathlib import Path
from typing import (
    Any, Callable, Dict, List, Literal, Mapping, NamedTuple, Optional, Sequence, Tuple, Union,
)

import numpy as np

from backend.services.collection import Collection, source_refs
from backend.services.image_source import ImageSource
from common.log_utils import log_debug, log_info, log_warning
from common.provenance import (
    ORIGIN_ATTRIBUTE_MODEL, ORIGIN_DETECTOR, ORIGIN_MANUAL, ORIGIN_PROPAGATION, labeller, now_iso, stamp,
)
from common.yaml_utils import file_stamp
from config import APP_VERSION, get_config

from .label_types import (
    LABEL_CHANNELS,
    RUN_SCOPES,
    Annotation,
    AnnotationSource,
    AttributeOrigin,
    AttributeSuggestion,
    ChannelSuggestions,
    ImageLabels,
    ImageSuggestions,
    LabelConfig,
    LabelProvenance,
    PROMOTED_STATUSES,
    Suggestion,
    SuggestionOrigin,
    SuggestionRun,
    SuggestionStatus,
)
from .label_storage import LabelFileError, LabelStorage
from .label_summary_derivation import invalidate_labels_summary_cache, summarize_datasets
from .suggestion_store import SuggestionFileError, SuggestionStore
from .bbox_transform import BBox, bbox_area, bbox_contains, bbox_iou, bbox_touches_edge
from .detection import (
    ClassMapper,
    DetectionModel,
    detection_to_suggestion,
    get_default_coco_mapper,
)
from .detection.attribute_model import AttributeGuess, AttributeModel


class SuggestionGoneError(Exception):
    """The suggestion a person acts on is no longer there to review: a later detection on
    the image (for example "Run labelling on dataset…" in the background) rewrote its
    suggestions, or it was already reviewed. Caught as KeyError (no suggestion has the id)
    or ValueError (not pending) as well, through the two subclasses."""


class SuggestionNotFoundError(SuggestionGoneError, KeyError):
    """No suggestion of the image channel has the id."""


class SuggestionNotPendingError(SuggestionGoneError, ValueError):
    """The suggestion with the id is no longer pending."""


class OverlayBox(NamedTuple):
    """One label box as the overlay draws it (coordinates normalised [0,1])."""
    display: str
    x_center: float
    y_center: float
    width: float
    height: float
    color: Tuple[int, int, int]
    is_auto: bool  # a suggestion pending review, not a label


class LabelRef(NamedTuple):
    """A label or a suggestion of one image channel, as items_at finds it."""
    kind: Literal["label", "suggestion"]
    item_id: int  # annotation_id of a label, suggestion_id of a suggestion
    item: Union[Annotation, Suggestion]


class SuggestResult(NamedTuple):
    """What suggest() stored for one image channel, by status of the new suggestions."""
    pending: int
    covered: int  # covered by a human label (of their class, or a box a person reclassified)
    rejected: int  # match a rejection remembered from an earlier run


@dataclasses.dataclass
class _ActiveRun:
    """An autolabel run begun on the open dataset or collection (begin_run → end_run).

    *template* is what every dataset's registry records; a collection registers it in
    a child the first time suggest() stores suggestions there, so *ids* maps each
    dataset key to the run id that dataset's registry gave it.
    """
    template: SuggestionRun
    ids: Dict[str, str]


# Decimal places of the IoU stored in a suggestion's ``covers``.
_COVER_IOU_DECIMALS = 4

# Statuses of a suggestion a person has not reviewed yet (coverage is recomputed for them).
_UNREVIEWED = (SuggestionStatus.PENDING, SuggestionStatus.COVERED)

# Statuses of a suggestion a label was created from (``label_id``).


def _detected(channel_suggestions: Optional[ChannelSuggestions]) -> bool:
    """Whether a channel was detected and not cleared since (LabelService.has_suggestions):
    a channel "Clear suggestions…" emptied keeps only what a person reviewed, with no run."""
    return channel_suggestions is not None and channel_suggestions.run is not None


def _matches(suggestion: Suggestion, reviewed: Sequence[Suggestion]) -> List[Tuple[float, Suggestion]]:
    """The *reviewed* suggestions *suggestion* is a new detection of, with their IoU, best
    first: same class and IoU >= ``suggestion_match_iou``. The one rule by which a
    later detection is recognised as something a person already reviewed (a rejection, a
    reclassified box)."""
    threshold = get_config().suggestion_match_iou
    found = [(bbox_iou(entry.bbox, suggestion.bbox), entry)
             for entry in reviewed if entry.class_id == suggestion.class_id]
    return sorted([match for match in found if match[0] >= threshold], key=lambda match: -match[0])


def _reclassified(suggestions: Sequence[Suggestion], labels: Sequence[Annotation]) -> List[Suggestion]:
    """The accepted or edited *suggestions* whose label now has another class
    (Suggestion.is_reclassified): a person said the box is not of the suggested class, so
    a detection of that class there is not new."""
    label_classes = {ann.annotation_id: ann.class_id for ann in labels}
    return [s for s in suggestions if s.is_reclassified(label_classes)]


def _remembered(suggestions: Sequence[Suggestion], labels: Sequence[Annotation]) -> List[Suggestion]:
    """What a person reviewed among an image channel's *suggestions* that a later run must
    not propose again: the rejections and the reclassified suggestions (_reclassified).

    The one rule of what is kept when the channel's run is replaced (suggest) or its
    suggestions are cleared (clear_suggestions); *forget_rejected* drops all of it there.
    """
    reclassified = _reclassified(suggestions, labels)
    return [s for s in suggestions
            if s.status == SuggestionStatus.REJECTED or any(s is r for r in reclassified)]


def _coverage(
    suggestion: Suggestion, labels: Sequence[Annotation], reclassified: Sequence[Suggestion],
) -> Optional[Dict[str, Any]]:
    """``covers`` of an unreviewed suggestion; None when nothing covers it (PENDING).

    A suggestion that matches a *reclassified* one (_matches) is covered by that one's
    label. Otherwise it is covered by the human label of its class it overlaps most, when
    that IoU reaches ``suggestion_cover_iou``: a label of another class never covers a
    suggestion (a bicycle is not hidden by its rider). ``iou`` is always the overlap with
    the box of the label cited (a reclassified label may have been moved too).
    """
    matched = _matches(suggestion, reclassified)
    if matched:
        best_id = matched[0][1].label_id
        best_iou = next(bbox_iou(ann.bbox, suggestion.bbox) for ann in labels if ann.annotation_id == best_id)
    else:
        best_iou, best_id = max(
            ((bbox_iou(ann.bbox, suggestion.bbox), ann.annotation_id)
             for ann in labels if ann.class_id == suggestion.class_id),
            default=(0.0, None),
        )
        if best_id is None or best_iou < get_config().suggestion_cover_iou:
            return None
    return {"label_id": best_id, "iou": round(best_iou, _COVER_IOU_DECIMALS)}


def _stored_suggestion(
    stored: ImageSuggestions,
    image_base: str,
    channel: str,
    suggestion_id: int,
    statuses: Sequence[SuggestionStatus],
    *,
    run_id: Optional[str] = None,
) -> Suggestion:
    """The suggestion with the id in *stored* (as read under the file's lock), when its
    status is one of *statuses*; with *run_id*, only while it is still that run's.

    Raises:
        SuggestionNotFoundError: the channel or the id is gone, or another run replaced it.
        SuggestionNotPendingError: the suggestion's status is not one of *statuses*.
    """
    channel_suggestions = stored.channels.get(channel)
    suggestion = None
    if channel_suggestions is not None:
        suggestion = next((s for s in channel_suggestions.suggestions if s.suggestion_id == suggestion_id), None)
        if suggestion is not None and run_id not in (None, suggestion.run or channel_suggestions.run):
            suggestion = None
    if suggestion is None:
        raise SuggestionNotFoundError(f"No suggestion {suggestion_id} for {channel}:{image_base}")
    if suggestion.status not in statuses:
        raise SuggestionNotPendingError(f"Suggestion {suggestion_id} of {channel}:{image_base} is "
                                        f"{suggestion.status.value}, not "
                                        f"{' or '.join(s.value for s in statuses)}")
    return suggestion


def _resync(channel: ChannelSuggestions, labels: Sequence[Annotation], removed: Sequence[int]) -> bool:
    """Bring *channel*'s statuses in line with its image's current *labels*; True if any changed.

    A suggestion accepted into a label of *removed* (ids of labels just deleted) becomes
    REJECTED. When it was carried over from an earlier run, the unreviewed suggestions
    that match it (_matches) are new detections of that box and become REJECTED too, as
    the next run would make them (suggest); detections of its own run are not. The other
    unreviewed ones are COVERED (with ``covers``) or PENDING again by _coverage.
    """
    changed = False
    rejected: List[Suggestion] = []
    for suggestion in channel.suggestions:
        if suggestion.status in PROMOTED_STATUSES and suggestion.label_id in removed:
            if suggestion.run is not None:  # reviewed in an earlier run (a reclassified one)
                rejected.append(suggestion)
            suggestion.status, suggestion.label_id = SuggestionStatus.REJECTED, None
            changed = True
    reclassified = _reclassified(channel.suggestions, labels)
    for suggestion in channel.suggestions:
        if suggestion.status in _UNREVIEWED and _matches(suggestion, rejected):
            suggestion.status, suggestion.covers = SuggestionStatus.REJECTED, None
            changed = True
        elif suggestion.status in _UNREVIEWED:
            covers = _coverage(suggestion, labels, reclassified)
            status = SuggestionStatus.COVERED if covers else SuggestionStatus.PENDING
            if (status, covers) != (suggestion.status, suggestion.covers):
                suggestion.status, suggestion.covers = status, covers
                changed = True
    return changed


# =============================================================================
# Label Service
# =============================================================================

class LabelService:
    """Label and suggestion operations for the open dataset or collection.

    Labels are addressed by annotation id, suggestions by suggestion id (each unique
    within its image channel). The schema (``load_config``) and the detector survive
    ``open``/``close``: only the dataset changes.

    Attributes:
        show_covered: Also show the COVERED suggestions (overlay, items_at callers),
            a debug view of what the detector proposed over existing labels.

    Thread Safety:
    - NOT thread-safe. Use from main thread or with external locking.
    """

    def __init__(self) -> None:
        self._config: Optional[LabelConfig] = None
        self._config_path: Optional[Path] = None

        # Open dataset or collection
        self._root: Optional[Path] = None
        self._source: Optional[ImageSource] = None
        # One label storage and one suggestion store per dataset: key '' for a lone
        # dataset, else the child key
        self._storages: Dict[str, LabelStorage] = {}
        self._suggestion_stores: Dict[str, SuggestionStore] = {}
        # Runs between begin_run and end_run, by the id begin_run returned
        self._active_runs: Dict[str, _ActiveRun] = {}

        # Detection model (lazy loaded)
        self._detector: Optional[DetectionModel] = None
        self._class_mapper: Optional[ClassMapper] = None
        # Attribute model (optional, lazy loaded): suggests attribute values of the boxes
        self._attribute_model: Optional[AttributeModel] = None

        self.show_covered = False

    # =========================================================================
    # Dataset
    # =========================================================================

    def open(self, root: Path, source: ImageSource) -> None:
        """Work on the dataset or collection at *root*; config and detector are kept.

        A collection routes each namespaced base ("<child key>/<local base>",
        Collection.resolve) to the LabelStorage and SuggestionStore of the child that
        owns it.

        Raises:
            RuntimeError: a run is still active (end_run it first).
        """
        self._check_no_active_run()
        self._root = Path(root)
        self._source = source
        datasets = {ref.key: (ref.path, ref.loader) for ref in source_refs(self._root, source)}
        self._storages = {
            key: LabelStorage(path, loader=loader, schema_version=self._schema_version)
            for key, (path, loader) in datasets.items()
        }
        self._suggestion_stores = {key: SuggestionStore(path) for key, (path, _) in datasets.items()}
        log_debug(f"Labels opened for {self._root} ({len(self._storages)} dataset(s))", "LABELS")

    def close(self) -> None:
        """Forget the open dataset or collection (config and detector are kept).

        Raises:
            RuntimeError: a run is still active (end_run it first).
        """
        self._check_no_active_run()
        self._root = None
        self._source = None
        self._storages = {}
        self._suggestion_stores = {}

    def _check_no_active_run(self) -> None:
        if self._active_runs:
            raise RuntimeError(f"Autolabel run(s) still active: {', '.join(self._active_runs)}")

    def _schema_version(self) -> Optional[str]:
        """schema_version of the loaded schema (the label file header), None without one."""
        return self._config.schema_version if self._config else None

    def _resolve(self, image_base: str) -> Tuple[str, str]:
        """Dataset key ('' for a lone dataset, else the child key) and local base of an image.

        Raises:
            RuntimeError: nothing is open.
            KeyError: a collection base no child owns (logged by Collection.resolve).
        """
        if self._source is None:
            raise RuntimeError("LabelService has no open dataset: call open() first")
        if not isinstance(self._source, Collection):
            return "", image_base
        resolved = self._source.resolve(image_base)
        if resolved is None:
            raise KeyError(f"No child dataset for collection base {image_base!r}")
        return resolved.child_key, resolved.local_base

    def _route(self, image_base: str) -> Tuple[LabelStorage, str]:
        """Storage and local base of an image of the open dataset or collection (see _resolve)."""
        key, local_base = self._resolve(image_base)
        return self._storages[key], local_base

    def dataset_key(self, image_base: str) -> str:
        """Key of the dataset that owns an image: '' for a lone dataset, else the child key.

        Raises:
            RuntimeError: nothing is open.
            KeyError: a collection base no child owns.
        """
        return self._resolve(image_base)[0]

    def read_image(self, image_base: str, channel: str, *, gray: bool = False) -> Optional[np.ndarray]:
        """Decode an image of the open dataset or collection (the source's read_image).

        Returns None when the channel has no image or it cannot be decoded.
        """
        if self._source is None:
            raise RuntimeError("LabelService has no open dataset: call open() first")
        return self._source.read_image(image_base, channel, gray=gray)

    # =========================================================================
    # Configuration
    # =========================================================================

    def load_config(self, config_path: Path) -> None:
        """Load the label schema; a loaded schema-dependent detector is reconfigured.

        Atomic: the schema is validated and the detector reconfigured before anything
        changes, so on failure the previous schema and detector are kept.

        Raises:
            ValueError: the schema is invalid (LabelConfig.from_yaml), or the detector
                rejects it.
        """
        new_config = LabelConfig.from_yaml(config_path)
        class_mapper = self._class_mapper
        if self._detector is not None and hasattr(self._detector, "configure_from_schema"):
            # A schema-dependent detector (Grounding DINO, or an ensemble holding one)
            # prompts the schema classes and returns schema ids: rebuild its prompts and
            # its identity mapper.
            self._detector.configure_from_schema(new_config)
            class_mapper = ClassMapper.identity(self._detector.supported_class_ids)
            log_info(f"Detector reconfigured for the new schema: {self._detector.get_model_info().name}")
        self._config = new_config
        self._config_path = Path(config_path)
        self._class_mapper = class_mapper
        log_info(f"Loaded label config: {len(self._config.classes)} classes")
        self._validate_mapper_attrs()

    @property
    def config(self) -> Optional[LabelConfig]:
        """Get current label configuration."""
        return self._config

    @property
    def is_ready(self) -> bool:
        """A schema is loaded and a dataset or collection is open."""
        return self._config is not None and self._source is not None

    # =========================================================================
    # Detection Model
    # =========================================================================

    def set_detector(
        self,
        detector: DetectionModel,
        class_mapper: Optional[ClassMapper] = None,
    ) -> None:
        """Set the detection model used for auto-detection; the previous one is unloaded.

        Args:
            detector: DetectionModel instance
            class_mapper: Optional mapper from model classes to schema classes.
                         If None, uses default COCO mapper.
        """
        if self._detector is not None and self._detector is not detector:
            self._detector.unload()
        self._detector = detector
        self._class_mapper = class_mapper or get_default_coco_mapper()
        log_info(f"Detector set: {detector.get_model_info().name}")
        self._validate_mapper_attrs()

    def load_detector(
        self,
        model_key: str,
        *,
        file_path: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
    ) -> None:
        """Load a detection model by key via the detector factory.

        All model-specific knowledge lives in ``detector_factory``; this
        method just bridges the factory and ``set_detector()``.

        Args:
            model_key: Key from ``detector_factory.list_available_models()``
                       (e.g. ``"gdino-base"``, ``"yolov8"``).
            file_path: Weights file (required for models that need one).
            confidence_threshold: Optional override for the model default.
        """
        from .detection.detector_factory import create_detector

        detector, mapper = create_detector(
            model_key,
            label_config=self._config,
            file_path=file_path,
            confidence_threshold=confidence_threshold,
        )
        self.set_detector(detector, mapper)

    def unload_detector(self) -> None:
        """Release the detection model and the attribute model (labels are already on disk)."""
        if self._detector is not None:
            self._detector.unload()
            self._detector = None
            self._class_mapper = None
        self.set_attribute_model(None)

    def set_attribute_model(self, model: Optional[AttributeModel]) -> None:
        """Set the attribute model that suggests attribute values (None: boxes only); the
        previous one is unloaded. The runs begun after it record it (begin_run)."""
        if self._attribute_model is not None and self._attribute_model is not model:
            self._attribute_model.unload()
        self._attribute_model = model

    @property
    def attribute_model(self) -> Optional[AttributeModel]:
        """The attribute model (None without one), for an autolabel run that shares it."""
        return self._attribute_model

    def load_models(self, channel: str) -> None:
        """Load the detector, and the attribute model when the schema suggests attributes on
        *channel* (_attribute_rules), so their weights revisions are known (begin_run,
        is_outdated). The attribute model is not loaded for a channel it has nothing to do on.

        Raises:
            RuntimeError: no detector.
        """
        if self._detector is None:
            raise RuntimeError("No detection model to load")
        self._detector.load()
        if self._attribute_rules(channel):
            self._attribute_model.load()

    def _attribute_rules(self, channel: str) -> Dict[str, Dict[str, AttributeSuggestion]]:
        """What the attribute model suggests on *channel*, per class id
        (LabelConfig.suggested_attributes); {} without an attribute model or a schema."""
        if self._attribute_model is None or self._config is None:
            return {}
        return self._config.suggested_attributes(channel)

    def _attribute_record(self, channel: str) -> Optional[Dict[str, Optional[str]]]:
        """The attribute model a run on *channel* records (SuggestionRun.attributes): None
        when it would suggest no attribute there."""
        return self._attribute_model.record() if self._attribute_rules(channel) else None

    @property
    def has_detector(self) -> bool:
        """Check if a detection model is configured."""
        return self._detector is not None

    @property
    def detector(self) -> Optional[Tuple[DetectionModel, ClassMapper]]:
        """The detection model and its class mapper (None without a model), for an
        autolabel run that shares them (autolabel_runner)."""
        if self._detector is None:
            return None
        return self._detector, self._class_mapper

    def _validate_mapper_attrs(self) -> None:
        """Warn if mapper-inferred attribute keys don't match loaded schema.

        Runs at detector-setup time so mismatches between
        ``DEFAULT_COCO_TO_ATTRS`` and the YAML schema are caught early
        instead of silently producing orphaned attributes at detection time.
        """
        if not self._config or not self._class_mapper:
            return
        mapper = self._class_mapper
        for model_id in mapper.mapped_model_classes:
            inferred = mapper.get_inferred_attrs(model_id)
            if not inferred:
                continue
            schema_id = mapper.to_schema(model_id)
            if schema_id is None:
                continue
            cls_def = self._config.classes.get(str(schema_id))
            if cls_def is None:
                continue
            for attr_key in inferred:
                if attr_key not in cls_def.attributes:
                    log_warning(
                        f"Mapper attr '{attr_key}' for model class {model_id} "
                        f"→ schema class '{cls_def.name}' ({cls_def.class_id}) "
                        f"not found in YAML schema attributes: "
                        f"{list(cls_def.attributes.keys())}"
                    )

    # =========================================================================
    # Reading
    # =========================================================================

    def _labels(self, image_base: str, channel: str) -> Optional[ImageLabels]:
        """Labels of an image, or None when its label file cannot be read (logged by LabelStorage)."""
        storage, local_base = self._route(image_base)
        try:
            return storage.load(channel, local_base)
        except LabelFileError:
            return None

    def annotations(self, image_base: str, channel: str) -> List[Annotation]:
        """Labels of an image (empty when none, or when its label file cannot be read)."""
        labels = self._labels(image_base, channel)
        return list(labels.annotations) if labels else []

    def _channel_suggestions(self, image_base: str, channel: str) -> Optional[ChannelSuggestions]:
        """Suggestions of an image channel; None when it has none or its suggestion file
        cannot be read (logged by SuggestionStore)."""
        key, local_base = self._resolve(image_base)
        try:
            return self._suggestion_stores[key].load(local_base).channels.get(channel)
        except SuggestionFileError:
            return None

    def has_suggestions(self, image_base: str, channel: str) -> bool:
        """True when a detection stored suggestions for an image channel, of any status
        (pending, covered, accepted, edited or rejected), and they were not cleared since.

        The one rule for "already detected" (the runner's scope ``missing``, the counts of
        the "Run labelling on dataset…" dialog, auto mode): an image whose suggestions a
        person rejected one by one has suggestions, so it is not detected again; one
        cleared with "Clear suggestions…" has none, even while what a person reviewed is
        kept (its rejections and reclassified suggestions, ChannelSuggestions.run is None),
        so it is detected again and what was kept filters the new detections. False as
        well when the channel has never been detected or its suggestion file cannot be
        read.
        """
        return _detected(self._channel_suggestions(image_base, channel))

    def pending(self, image_base: str, channel: str, *, include_covered: bool = False) -> List[Suggestion]:
        """Suggestions of an image channel waiting for review (PENDING, plus COVERED
        with *include_covered*); empty when its suggestion file cannot be read."""
        statuses = _UNREVIEWED if include_covered else (SuggestionStatus.PENDING,)
        channel_suggestions = self._channel_suggestions(image_base, channel)
        if channel_suggestions is None:
            return []
        return [s for s in channel_suggestions.suggestions if s.status in statuses]

    def items_at(
        self,
        image_base: str,
        channel: str,
        x: float,
        y: float,
        *,
        to_display: Optional[Callable[[BBox], Optional[BBox]]] = None,
        include_covered: bool = False,
    ) -> List[LabelRef]:
        """Labels and pending suggestions whose box contains the normalised point,
        smallest area first (the box a click most likely means).

        Args:
            x, y: Point in normalised coordinates of the frame the boxes are tested in.
            to_display: Maps a stored box (original image coordinates) to the displayed
                frame (aligned / undistorted view) before testing; a box it maps to None
                is not shown, so it is never hit. None tests the stored boxes as they are.
            include_covered: Also test the COVERED suggestions.
        """
        refs = [LabelRef("label", a.annotation_id, a) for a in self.annotations(image_base, channel)]
        refs += [
            LabelRef("suggestion", s.suggestion_id, s)
            for s in self.pending(image_base, channel, include_covered=include_covered)
        ]
        hits = []
        for ref in refs:
            box = to_display(ref.item.bbox) if to_display else ref.item.bbox
            if box is not None and bbox_contains(box, x, y):
                hits.append((bbox_area(box), ref))
        return [ref for _, ref in sorted(hits, key=lambda hit: hit[0])]

    def overlay_signature(self, image_base: str, channel: str) -> Tuple[Any, ...]:
        """Signature of what the overlay draws for an image channel (overlay cache invalidation).

        (label file stamp, suggestion file stamp, show_covered, compact overlay boxes):
        computed for every image, labelled or not, so suggestions written by another
        program also redraw the overlay.
        """
        key, local_base = self._resolve(image_base)
        compact = tuple(
            (box.display, round(box.x_center, 4), round(box.y_center, 4),
             round(box.width, 4), round(box.height, 4), box.is_auto)
            for box in self.overlay_boxes(image_base, channel)
        )
        return (
            file_stamp(self._storages[key].label_path(channel, local_base)),
            file_stamp(self._suggestion_stores[key].path_for(local_base)),
            self.show_covered,
            compact,
        )

    # =========================================================================
    # Display (schema-driven)
    # =========================================================================

    def describe(self, item: Union[Annotation, Suggestion], *, short: bool = False) -> str:
        """Text naming a label or a suggestion: "id: name", plus (unless *short*) its
        class attributes listed in the schema, the detection score of a suggestion and
        "⚠" when a neighbouring frame contradicts a label attribute nobody has
        reviewed yet (Annotation.open_conflicts)."""
        cls_def = self._config.classes.get(item.class_id) if self._config else None
        cls_name = cls_def.name if cls_def else item.class_id
        text = f"{item.class_id}: {cls_name}" if item.class_id != cls_name else cls_name
        if short:
            return text
        if cls_def:
            values = [
                str(item.attributes[key]) for key in cls_def.attributes
                if item.attributes.get(key) not in (None, "", "unknown")
            ]
            if values:
                text += f" ({', '.join(values)})"
        if isinstance(item, Suggestion) and item.score < 1.0:
            text += f" {item.score:.0%}"
        if isinstance(item, Annotation) and item.open_conflicts():
            text += " ⚠"
        return text

    def overlay_boxes(self, image_base: str, channel: str) -> List[OverlayBox]:
        """Labels and pending suggestions of an image as the overlay draws them
        (described, coloured by class; suggestions as is_auto, the COVERED ones only
        with show_covered)."""
        from backend.utils.labels import class_color

        items: List[Union[Annotation, Suggestion]] = [
            *self.annotations(image_base, channel),
            *self.pending(image_base, channel, include_covered=self.show_covered),
        ]
        boxes: List[OverlayBox] = []
        for item in items:
            cls_def = self._config.classes.get(item.class_id) if self._config else None
            x, y, w, h = item.bbox
            boxes.append(OverlayBox(
                self.describe(item), x, y, w, h,
                class_color(cls_def.name if cls_def else item.class_id),
                isinstance(item, Suggestion),
            ))
        return boxes

    # =========================================================================
    # Label changes (by annotation id; each one is written at once and stamped)
    # =========================================================================

    def add_manual(
        self,
        image_base: str,
        channel: str,
        class_id: str,
        bbox: BBox,
        attributes: Mapping[str, Any],
    ) -> int:
        """Add a box drawn by a person (MANUAL, created stamp) and return its id.

        Raises:
            ValueError: an attribute value the schema does not allow (nothing is added).
        """
        self._validate_attributes(class_id, attributes)
        storage, local_base = self._route(image_base)
        ann = Annotation(
            class_id=class_id,
            bbox=tuple(bbox),
            source=AnnotationSource.MANUAL,
            attributes=dict(attributes),
            provenance=LabelProvenance(created=stamp(ORIGIN_MANUAL)),
        )
        ann_id = storage.add(channel, local_base, ann)
        self._sync_suggestions(image_base, channel)
        return ann_id

    def edit(
        self,
        image_base: str,
        channel: str,
        ann_id: int,
        *,
        class_id: Optional[str] = None,
        bbox: Optional[BBox] = None,
        attributes: Optional[Mapping[str, Any]] = None,
        reviewed: Sequence[str] = (),
    ) -> bool:
        """Change a label (None keeps a field); it gets a ``modified`` stamp (manual).

        *attributes* REPLACE the current ones and are checked against the schema
        (AttributeDefinition.validate_value). The suggested_attrs and attr_conflicts
        of the keys whose value the edit changed or removed are cleared: a person
        set them. The *reviewed* keys (shown highlighted to the person, who saved
        them) lose their suggested mark, and their conflicts are kept as reviewed
        (``"reviewed": True``, no longer shown) so propagation does not flag the
        same contradiction again; a conflict the new value agrees with is dropped.

        Returns:
            False when no annotation has the id.

        Raises:
            ValueError: an attribute value the schema does not allow (nothing is changed).
        """
        storage, local_base = self._route(image_base)
        labels = storage.load(channel, local_base)
        ann = labels.get_annotation(ann_id)
        if ann is None:
            return False
        new_class_id = str(class_id) if class_id is not None else ann.class_id
        if attributes is not None:
            self._validate_attributes(new_class_id, attributes)
            changed = {
                key for key in set(ann.attributes) | set(attributes)
                if ann.attributes.get(key) != attributes.get(key)
            }
            ann.suggested_attrs = sorted(
                key for key in ann.suggested_attrs if key in attributes and key not in changed
            )
            ann.attr_conflicts = {
                key: conflict for key, conflict in ann.attr_conflicts.items()
                if key in attributes and (key not in changed or key in reviewed)
            }
            ann.attributes = dict(attributes)
        ann.suggested_attrs = [key for key in ann.suggested_attrs if key not in reviewed]
        ann.attr_conflicts = {
            key: {**conflict, "reviewed": True} if key in reviewed else conflict
            for key, conflict in ann.attr_conflicts.items()
            if key not in reviewed or ann.attributes.get(key) != conflict.get("value")
        }
        ann.class_id = new_class_id
        if bbox is not None:
            ann.bbox = tuple(bbox)
        ann.provenance.modified = stamp(ORIGIN_MANUAL)
        storage.write(channel, local_base, labels)
        log_debug(f"Edited annotation {ann_id} in {channel}/{image_base}", "LABELS")
        self._sync_suggestions(image_base, channel)
        return True

    def _validate_attributes(self, class_id: str, attributes: Mapping[str, Any]) -> None:
        """Raise ValueError for a value the schema does not allow (keys it does not define pass)."""
        if self._config is None:
            return
        cls_def = self._config.classes.get(class_id)
        definitions = {**self._config.universal_attrs, **(cls_def.attributes if cls_def else {})}
        for key, value in attributes.items():
            definition = definitions.get(key)
            if definition is not None and not definition.validate_value(value):
                raise ValueError(f"Invalid value {value!r} for attribute {key!r} of class {class_id}")

    def delete(self, image_base: str, channel: str, ann_id: int) -> bool:
        """Delete a label by id. False if no annotation has the id.

        The suggestion the label was accepted from becomes REJECTED, so a later run
        does not propose it again; suggestions it covered are pending again.
        """
        storage, local_base = self._route(image_base)
        if storage.remove(channel, local_base, ann_id) is None:
            return False
        self._sync_suggestions(image_base, channel, removed=(ann_id,))
        return True

    def clear(self, image_base: str, channels: Sequence[str] = LABEL_CHANNELS) -> int:
        """Remove every label of an image in *channels* (written at once); return how many.

        As with delete(), the suggestions they were accepted from become REJECTED.
        """
        storage, local_base = self._route(image_base)
        count = 0
        for channel in channels:
            removed = tuple(a.annotation_id for a in storage.load(channel, local_base).annotations)
            count += storage.clear(channel, local_base)
            if removed:
                self._sync_suggestions(image_base, channel, removed=removed)
        return count

    def fill_attributes(
        self,
        image_base: str,
        channel: str,
        fills: Mapping[int, Mapping[str, Any]],
        conflicts: Mapping[int, Mapping[str, Any]],
    ) -> int:
        """Fill empty attributes and record conflicts, per annotation id (one write).

        A value in *fills* is set only where the annotation has none, and its key is
        added to suggested_attrs (a machine filled it). *conflicts* entries
        (``{key: {...}}``) are recorded in attr_conflicts where the key has none
        (a recorded conflict, open or reviewed, is kept). Unknown ids are ignored.
        Each changed annotation gets a ``modified`` stamp (propagation). Boxes and
        classes do not change, so suggestion coverage stays as it is.

        Returns:
            Number of annotations changed.
        """
        storage, local_base = self._route(image_base)
        labels = storage.load(channel, local_base)
        changed = 0
        for ann_id in set(fills) | set(conflicts):
            ann = labels.get_annotation(ann_id)
            if ann is None:
                continue
            filled = {k: v for k, v in fills.get(ann_id, {}).items() if ann.attributes.get(k) is None}
            flagged = {
                k: dict(v) for k, v in conflicts.get(ann_id, {}).items() if k not in ann.attr_conflicts
            }
            if not filled and not flagged:
                continue
            ann.attributes.update(filled)
            ann.suggested_attrs = sorted(set(ann.suggested_attrs) | set(filled))
            ann.attr_conflicts.update(flagged)
            ann.provenance.modified = stamp(ORIGIN_PROPAGATION)
            changed += 1
        if changed:
            storage.write(channel, local_base, labels)
        return changed

    @staticmethod
    def _update_suggestions(
        store: SuggestionStore, local_base: str, fn: Callable[[ImageSuggestions], None],
    ) -> ImageSuggestions:
        """The one write of an image's suggestion file: SuggestionStore.update, then drop
        the dataset's label summary cache (its review counts may have changed), as
        LabelStorage.write does after every label write. The cache is dropped even when
        the update fails, since the file may have been written."""
        try:
            return store.update(local_base, fn)
        finally:
            invalidate_labels_summary_cache(store.dataset_path)

    def _sync_suggestions(self, image_base: str, channel: str, *, removed: Sequence[int] = ()) -> None:
        """After a label change of an image channel, bring its suggestions in line (_resync).

        Writes the suggestion file only when a status changed. A suggestion file that
        cannot be read or written is left as it is (logged): the label change stands,
        and the next label change of the image recomputes the coverage (a deleted
        label's suggestion then stays as it was instead of becoming REJECTED).
        """
        key, local_base = self._resolve(image_base)
        store = self._suggestion_stores[key]
        try:
            current = store.load(local_base).channels.get(channel)
        except SuggestionFileError:
            log_warning(f"Suggestions of {channel}:{image_base} not updated after a label change", "LABELS")
            return
        if current is None:
            return
        labels = self._storages[key].load(channel, local_base).annotations
        if not _resync(copy.deepcopy(current), labels, removed):
            return

        def apply(stored: ImageSuggestions) -> None:
            if channel in stored.channels:
                _resync(stored.channels[channel], labels, removed)

        try:
            self._update_suggestions(store, local_base, apply)
        except (SuggestionFileError, OSError) as exc:
            log_warning(f"Suggestions of {channel}:{image_base} not updated after a label change: {exc}", "LABELS")

    # =========================================================================
    # Suggestions (review: one transition to a label, _promote)
    # =========================================================================

    def accept(self, image_base: str, channel: str, suggestion_id: int) -> int:
        """Accept a pending suggestion as it is; return the id of the label created.

        Raises:
            SuggestionNotFoundError (a KeyError): no suggestion of the image channel has the id.
            SuggestionNotPendingError (a ValueError): the suggestion is not pending.
            SuggestionFileError: the suggestion file cites a run the registry does not have.
        """
        return self._promote(image_base, channel, suggestion_id, SuggestionStatus.ACCEPTED)

    def accept_all(self, image_base: str, channel: str) -> int:
        """Accept every pending suggestion of an image channel; return how many.

        A suggestion that an accepted one covers (same class, overlapping) is no longer
        pending and is not accepted twice.

        Raises:
            SuggestionFileError: the suggestion file cites a run the registry does not have.
        """
        count = 0
        while pending := self.pending(image_base, channel):
            self._promote(image_base, channel, pending[0].suggestion_id, SuggestionStatus.ACCEPTED)
            count += 1
        return count

    def accept_edited(
        self,
        image_base: str,
        channel: str,
        suggestion_id: int,
        *,
        class_id: str,
        bbox: BBox,
        attributes: Mapping[str, Any],
        reviewed: Sequence[str] = (),
    ) -> int:
        """Accept a pending suggestion with a person's changes; return the id of the label.

        *attributes* replace the inferred ones (checked against the schema). An
        inferred key keeps its suggested mark only while its value is unchanged and
        it is not in *reviewed* (shown highlighted to the person, who saved it), as in
        edit().

        Raises:
            SuggestionNotFoundError (a KeyError): no suggestion of the image channel has the id.
            SuggestionNotPendingError (a ValueError): the suggestion is not pending.
            ValueError: an attribute value the schema does not allow (nothing is changed).
            SuggestionFileError: the suggestion file cites a run the registry does not have.
        """
        self._validate_attributes(str(class_id), attributes)
        return self._promote(
            image_base, channel, suggestion_id, SuggestionStatus.EDITED,
            {"class_id": str(class_id), "bbox": tuple(bbox), "attributes": dict(attributes),
             "reviewed": tuple(reviewed)},
        )

    def review_annotation(self, image_base: str, channel: str, suggestion_id: int) -> Annotation:
        """The label accepting a suggestion as it is would create, not stored (what the
        edit dialog shows before accept_edited).

        Raises:
            SuggestionNotFoundError (a KeyError): no suggestion of the image channel has the id.
            SuggestionFileError: the suggestion file cites a run the registry does not have.
        """
        _, _, suggestion, run = self._find_suggestion(image_base, channel, suggestion_id)
        return self._annotation_from(suggestion, run, SuggestionStatus.ACCEPTED)

    def reject(self, image_base: str, channel: str, suggestion_id: int) -> bool:
        """Reject an unreviewed (pending or covered) suggestion; later runs do not propose
        it again. False when no unreviewed suggestion has the id (checked under the file's
        lock, so a run that rewrote the image meanwhile is seen).

        Raises:
            SuggestionFileError: the suggestion file cannot be read (nothing is written).
        """
        key, local_base = self._resolve(image_base)

        def apply(stored: ImageSuggestions) -> None:
            suggestion = _stored_suggestion(stored, image_base, channel, suggestion_id, _UNREVIEWED)
            suggestion.status, suggestion.covers = SuggestionStatus.REJECTED, None

        try:
            self._update_suggestions(self._suggestion_stores[key], local_base, apply)
        except SuggestionGoneError:
            return False
        return True

    def clear_suggestions(self, bases: Optional[Sequence[str]] = None, *, forget_rejected: bool = False) -> int:
        """Remove the suggestions of *bases* (every image of the open dataset or collection
        when None); return how many. What a person reviewed (_remembered: the rejections
        and the reclassified suggestions) is kept, as suggest keeps it, so later runs do
        not propose it again, unless *forget_rejected*, which removes it too. The run
        registries are never touched (SuggestionStore.clear).

        Raises:
            LabelFileError: an image's label file cannot be read (its suggestions are kept).
            SuggestionFileError: an image's suggestion file cannot be read.
        """
        by_dataset: Dict[str, Optional[List[str]]] = {}
        if bases is None:
            by_dataset = dict.fromkeys(self._suggestion_stores)
        else:
            for base in bases:
                key, local_base = self._resolve(base)
                by_dataset.setdefault(key, []).append(local_base)
        removed = 0
        for key, local_bases in by_dataset.items():
            store, storage = self._suggestion_stores[key], self._storages[key]

            def remembered(local_base: str, channel: str, suggestions: List[Suggestion],
                           storage: LabelStorage = storage) -> List[Suggestion]:
                # The labels are read only when a suggestion may be reclassified
                labels = (storage.load(channel, local_base).annotations
                          if any(s.status in PROMOTED_STATUSES for s in suggestions) else [])
                return _remembered(suggestions, labels)

            try:
                removed += store.clear(local_bases, keep=None if forget_rejected else remembered)
            finally:  # its review counts changed (see _update_suggestions)
                invalidate_labels_summary_cache(store.dataset_path)
        return removed

    def is_outdated(self, image_base: str, channel: str) -> bool:
        """True when an image channel's suggestions came from another model or schema.

        Compares the run that produced them with the loaded schema (sha256) and, when a
        detector is loaded, with its model key and its weights revision (the revision
        only once the detector knows it, i.e. it is loaded), and with the attribute model
        a run on the channel would record now (_attributes_outdated). A run missing from
        the registry counts as outdated. False when the channel has no suggestions
        (has_suggestions).

        Raises:
            RuntimeError: no schema is loaded.
        """
        if self._config is None:
            raise RuntimeError("No label schema loaded: call load_config() first")
        key, local_base = self._resolve(image_base)
        store = self._suggestion_stores[key]
        channel_suggestions = store.load(local_base).channels.get(channel)
        if not _detected(channel_suggestions):
            return False
        run = store.runs().get(channel_suggestions.run)
        if run is None:
            log_warning(f"Run {channel_suggestions.run} of {channel}:{image_base} is not in the registry", "LABELS")
            return True
        if run.config["sha256"] != self._config.sha256:
            return True
        if self._detector is None:
            return False
        info = self._detector.get_model_info()
        if run.model["key"] != info.key:
            return True
        if info.revision is not None and run.model["revision"] != info.revision:
            return True
        return self._attributes_outdated(run)

    def _attributes_outdated(self, run: SuggestionRun) -> bool:
        """True when *run* did not suggest attributes with the attribute model a new run on
        its channel would use (_attribute_record): one of them has none, the keys differ, or
        (once the current model is loaded) the weights revisions differ."""
        current = self._attribute_record(run.channel)
        recorded = run.attributes
        if current is None or recorded is None:
            return (current is None) != (recorded is None)
        if recorded["key"] != current["key"]:
            return True
        return current["revision"] is not None and recorded["revision"] != current["revision"]

    def _find_suggestion(
        self, image_base: str, channel: str, suggestion_id: int,
    ) -> Tuple[SuggestionStore, str, Suggestion, SuggestionRun]:
        """Store, local base, the suggestion with the id and the run that produced it.

        Raises:
            SuggestionNotFoundError (a KeyError): no suggestion of the image channel has the id.
            SuggestionFileError: the suggestion file cites a run that is not in the run
                registry (a copied or hand-edited file), so the label's origin is unknown.
        """
        key, local_base = self._resolve(image_base)
        store = self._suggestion_stores[key]
        channel_suggestions = store.load(local_base).channels.get(channel)
        suggestion = next(
            (s for s in (channel_suggestions.suggestions if channel_suggestions else [])
             if s.suggestion_id == suggestion_id),
            None,
        )
        if suggestion is None:
            raise SuggestionNotFoundError(f"No suggestion {suggestion_id} for {channel}:{image_base}")
        run_id = suggestion.run or channel_suggestions.run
        run = store.runs().get(run_id)
        if run is None:
            raise SuggestionFileError(
                store.path_for(local_base),
                LookupError(f"it cites run {run_id!r}, which the run registry "
                            f"({get_config().autolabel_runs_filename}) does not have"),
            )
        return store, local_base, suggestion, run

    def _annotation_from(self, suggestion: Suggestion, run: SuggestionRun, review: SuggestionStatus) -> Annotation:
        """The REVIEWED label a suggestion of *run* becomes: its attributes (all of them
        still suggested), a created stamp (origin detector, by the labeller), the
        suggestion's self-contained origin (model, schema, score, phrase, run) and, when
        the attribute model suggested some of its values, ``provenance.attributes``."""
        origin = SuggestionOrigin(
            model=str(run.model["key"]),
            model_id=run.model["id"],
            model_revision=run.model["revision"],
            runtime=run.model["runtime"],
            score=suggestion.score,
            phrase=suggestion.phrase,
            run=run.run_id,
            generated={"at": run.started, "app_version": run.app_version},
            config=dict(run.config),
            review=review.value,
        )
        attributes_origin = None
        if suggestion.attribute_scores and run.attributes:
            attributes_origin = AttributeOrigin(
                model=dict(run.attributes),
                values={name: suggestion.attributes.get(name) for name in suggestion.attribute_scores},
                scores=dict(suggestion.attribute_scores), at=run.started)
        return Annotation(
            class_id=suggestion.class_id,
            bbox=tuple(suggestion.bbox),
            source=AnnotationSource.REVIEWED,
            attributes=dict(suggestion.attributes),
            suggested_attrs=sorted(suggestion.attributes),
            provenance=LabelProvenance(created=stamp(ORIGIN_DETECTOR), suggestion=origin,
                                       attributes=attributes_origin),
        )

    def _promote(
        self,
        image_base: str,
        channel: str,
        suggestion_id: int,
        review: SuggestionStatus,
        overrides: Optional[Mapping[str, Any]] = None,
    ) -> int:
        """The one transition from a suggestion to a label; return the label's id.

        Builds the label (_annotation_from), applies a person's *overrides* (class_id,
        bbox, attributes, reviewed; see accept_edited), then, holding the suggestion
        file's lock, checks that the suggestion is still there and pending, writes the
        label and the suggestion's status (*review*, with the label id), recomputing the
        coverage of the other suggestions in the same write. A run that rewrote the image
        since the suggestion was read (e.g. "Run labelling on dataset…" in the background)
        is seen under the lock: nothing is written. When the suggestion file cannot be
        written after the label was, the label is removed again.

        Raises:
            SuggestionNotFoundError (a KeyError): no suggestion of the image channel has the
                id, or a later run replaced it.
            SuggestionNotPendingError (a ValueError): the suggestion is not pending.
            SuggestionFileError: the suggestion file cites a run the registry does not have.
            OSError: the label or the suggestion file could not be written.
        """
        store, local_base, suggestion, run = self._find_suggestion(image_base, channel, suggestion_id)
        ann = self._annotation_from(suggestion, run, review)
        if overrides:
            reviewed = overrides["reviewed"]
            ann.class_id, ann.bbox, ann.attributes = (
                overrides["class_id"], overrides["bbox"], dict(overrides["attributes"]))
            ann.suggested_attrs = sorted(
                key for key, value in suggestion.attributes.items()
                if ann.attributes.get(key) == value and key not in reviewed
            )
        storage, _ = self._route(image_base)
        written: List[int] = []  # the label's id, once written

        def apply(stored: ImageSuggestions) -> None:
            item = _stored_suggestion(stored, image_base, channel, suggestion_id,
                                      (SuggestionStatus.PENDING,), run_id=run.run_id)
            written.append(storage.add(channel, local_base, ann))
            item.status, item.label_id, item.covers = review, written[0], None
            _resync(stored.channels[channel], storage.load(channel, local_base).annotations, ())

        try:
            self._update_suggestions(store, local_base, apply)
        except BaseException:
            if written:  # never leave a label whose suggestion still looks unreviewed
                try:
                    storage.remove(channel, local_base, written[0])
                except (OSError, LabelFileError) as undo_exc:  # keep the error that matters
                    log_warning(f"Label {written[0]} of {channel}:{image_base} kept although its "
                                f"suggestion could not be marked {review.value}: {undo_exc}", "LABELS")
            raise
        log_debug(f"Suggestion {suggestion_id} of {channel}:{image_base} {review.value} "
                  f"as label {written[0]}", "LABELS")
        return written[0]

    # =========================================================================
    # Autolabel runs and detection
    # =========================================================================

    def begin_run(self, *, origin: str, channel: str, scope: str) -> str:
        """Begin an autolabel run of the loaded detector over a channel; return its id.

        Loads the models first (load_models), so the run records the exact weights
        revisions. The run records who started it (labeller), from where (*origin*:
        ORIGIN_GUI or ORIGIN_CLI), the model, the schema, the detection thresholds that
        every suggest() under it uses and the attribute model, when the schema suggests
        attributes on the channel (``attributes``, else None). A lone dataset registers it at once and the id is its
        registry's; a collection registers it in each child when suggest() first
        stores suggestions there, and the id only addresses it in this service.

        Raises:
            RuntimeError: no detector, schema or dataset.
            ValueError: *scope* is not one of RUN_SCOPES, or the detector has no model
                key (SuggestionStore.begin_run).
        """
        if self._detector is None or self._config is None or self._source is None:
            raise RuntimeError("An autolabel run needs a detector, a label schema and an open dataset")
        if scope not in RUN_SCOPES:
            raise ValueError(f"Unknown run scope {scope!r} (expected one of {', '.join(RUN_SCOPES)})")
        self.load_models(channel)
        info = self._detector.get_model_info()
        thresholds = {
            "default": info.confidence_threshold,
            "classes": {c.class_id: c.min_confidence_for(channel) for c in self._config.classes.values()
                        if c.min_confidence_for(channel) is not None},
        }
        template = SuggestionRun(
            run_id="",
            started=now_iso(),
            finished=None,
            app_version=APP_VERSION,
            by=labeller(),
            origin=origin,
            channel=channel,
            model={"key": info.key, "id": info.model_id, "revision": info.revision, "runtime": info.runtime},
            config=self._config.record(),
            thresholds=thresholds,
            scope=scope,
            attributes=self._attribute_record(channel),
        )
        active = _ActiveRun(template, {})
        if isinstance(self._source, Collection):
            run_id = f"{template.started}-{uuid.uuid4().hex[:8]}"
        else:
            run_id = self._dataset_run_id(active, "")
        self._active_runs[run_id] = active
        log_info(f"Autolabel run {run_id} begun ({origin}, {channel}, scope {scope})", "LABELS")
        return run_id

    def _dataset_run_id(self, active: _ActiveRun, key: str) -> str:
        """Id of *active* in dataset *key*'s registry, registering it there the first time."""
        if key not in active.ids:
            active.ids[key] = self._suggestion_stores[key].begin_run(dataclasses.replace(active.template))
        return active.ids[key]

    def end_run(self, run_id: str, *, images: int, errors: int, cancelled: bool) -> None:
        """Finish a run begun by begin_run: record when it ended, the images it processed,
        the images that failed and whether it was cancelled. A collection records these
        totals on the run of every child it stored suggestions in: a child's run counts
        the whole collection's images and errors, not only its own.

        Raises:
            KeyError: no active run has the id.
        """
        active = self._active_runs.pop(run_id)
        finished = now_iso()
        for key, dataset_run_id in active.ids.items():
            self._suggestion_stores[key].finish_run(
                dataset_run_id, finished=finished, images=images, errors=errors, cancelled=cancelled)
        log_info(f"Autolabel run {run_id} ended: {images} image(s), {errors} error(s)"
                 f"{', cancelled' if cancelled else ''}", "LABELS")

    def prune_runs(self) -> int:
        """Remove from each open dataset's run registry the finished runs that neither a
        label nor a suggestion cites (SuggestionStore.prune_runs); return how many.

        The labels are those of every label file of the dataset (LabelStorage.bases),
        trashed images included: trashing an image leaves its labels in place, and their
        ``provenance.suggestion.run`` keeps citing the run. A dataset with a label or
        suggestion file that cannot be read is left as it is (logged): a run that file
        cites would be lost.
        """
        removed = 0
        for key, storage in self._storages.items():
            try:
                cited = {
                    ann.provenance.suggestion.run
                    for channel in LABEL_CHANNELS
                    for base in storage.bases(channel)
                    for ann in storage.load(channel, base).annotations
                    if ann.provenance.suggestion is not None and ann.provenance.suggestion.run
                }
                removed += self._suggestion_stores[key].prune_runs(cited)
            except (LabelFileError, SuggestionFileError) as exc:
                log_warning(f"Autolabel runs of {storage.dataset_path} not pruned: {exc}", "LABELS")
        return removed

    def suggest(
        self, image_base: str, channel: str, *, run_id: str, forget_rejected: bool = False,
    ) -> SuggestResult:
        """Detect on an image channel and store the result as its suggestions.

        The image is read through the open source and detected at the run's thresholds:
        the detector runs at the lowest one, then each class keeps the boxes at or above
        its ``min_confidence`` on the run's channel (the detector default for the others). A box touching
        the image border gets ``truncation``. When the run has an attribute model, it fills
        the attributes the schema suggests on the channel that the detector left empty
        (_guess_attributes), with their probabilities in ``attribute_scores``. Each new
        suggestion is:

        - REJECTED when it matches a rejection remembered from an earlier run (same
          class, IoU >= ``suggestion_match_iou``); it replaces that rejection;
        - COVERED when it matches, by the same rule, an accepted or edited suggestion
          whose label a person gave another class (it is covered by that label), or
          when a human label of the same class overlaps it (IoU >= ``suggestion_cover_iou``);
          ``covers`` = {label_id, iou};
        - PENDING otherwise.

        Only the last run of the channel is kept: its earlier pending, covered and
        accepted entries are dropped, and what a person reviewed (_remembered: the
        rejections not matched again and the reclassified suggestions) is carried over
        with its own run, so it is never proposed again. *forget_rejected* forgets all of
        it: nothing is carried over and nothing filters the new detections. Only the
        suggestion file is written, never a label file.

        Raises:
            KeyError: no active run has *run_id*.
            RuntimeError: the run was begun with another detector or schema.
            ValueError: the run is for another channel, or the image cannot be read.
            LabelFileError: the image's label file cannot be read (nothing is written).
            SuggestionFileError: its suggestion file cannot be read (nothing is written).
        """
        active = self._active_runs[run_id]
        run = active.template
        if run.channel != channel:
            raise ValueError(f"Run {run_id} labels {run.channel}, not {channel}")
        self._check_run_matches(run_id, run)
        key, local_base = self._resolve(image_base)
        labels = self._storages[key].load(channel, local_base).annotations
        image = self._source.read_image(image_base, channel)
        if image is None:
            raise ValueError(f"No readable {channel} image for {image_base}")
        default = run.thresholds["default"]
        class_minimums = run.thresholds["classes"]
        detections = self._detector.detect(image, min([default, *class_minimums.values()]))
        candidates = [
            s for s in (detection_to_suggestion(d, self._class_mapper, suggestion_id=0) for d in detections)
            if s is not None and s.score >= class_minimums.get(s.class_id, default)
        ]
        guesses = self._guess_attributes(image, channel, [(s.class_id, s.bbox, s.attributes) for s in candidates])
        for candidate, guess in zip(candidates, guesses):
            candidate.attributes.update({name: g.value for name, g in guess.items()})
            candidate.attribute_scores = {name: g.probability for name, g in guess.items()}
        dataset_run_id = self._dataset_run_id(active, key)

        def apply(stored: ImageSuggestions) -> None:
            previous = stored.channels.get(channel)
            remembered = [] if previous is None or forget_rejected else previous.carried(
                _remembered(previous.suggestions, labels))
            rejections = [s for s in remembered if s.status == SuggestionStatus.REJECTED]
            reclassified = [s for s in remembered if s.status in PROMOTED_STATUSES]
            current = ChannelSuggestions(run=dataset_run_id, next_id=previous.next_id if previous else 1)
            fresh: List[Suggestion] = []
            for candidate in candidates:
                suggestion = dataclasses.replace(copy.deepcopy(candidate), suggestion_id=current.next_id)
                current.next_id += 1
                if not suggestion.attributes.get("truncation") and bbox_touches_edge(suggestion.bbox):
                    suggestion.attributes["truncation"] = True
                matched = [entry for _, entry in _matches(suggestion, rejections)]
                if matched:
                    suggestion.status = SuggestionStatus.REJECTED
                    rejections = [r for r in rejections if all(r is not m for m in matched)]
                elif covers := _coverage(suggestion, labels, reclassified):
                    suggestion.status, suggestion.covers = SuggestionStatus.COVERED, covers
                fresh.append(suggestion)
            current.suggestions = rejections + reclassified + fresh
            if current.suggestions:
                stored.channels[channel] = current
            else:
                stored.channels.pop(channel, None)

        written = self._update_suggestions(self._suggestion_stores[key], local_base, apply)
        fresh_statuses = [s.status for s in written.channels[channel].suggestions
                          if s.run is None] if channel in written.channels else []
        result = SuggestResult(
            pending=fresh_statuses.count(SuggestionStatus.PENDING),
            covered=fresh_statuses.count(SuggestionStatus.COVERED),
            rejected=fresh_statuses.count(SuggestionStatus.REJECTED),
        )
        log_debug(f"Suggestions for {channel}:{image_base} ({len(detections)} detections): {result}", "DETECTION")
        return result

    def suggest_once(
        self, image_base: str, channel: str, *, origin: str, forget_rejected: bool = False,
    ) -> SuggestResult:
        """suggest() on one image channel under a run of its own (scope ``all``), begun and
        ended around it: the run records one image, or one error when suggest() raises
        (which is re-raised). Raises what begin_run raises.
        """
        run_id = self.begin_run(origin=origin, channel=channel, scope="all")
        succeeded = False
        try:
            result = self.suggest(image_base, channel, run_id=run_id, forget_rejected=forget_rejected)
            succeeded = True
        finally:
            self.end_run(run_id, images=int(succeeded), errors=int(not succeeded), cancelled=False)
        return result

    def _check_run_matches(self, run_id: str, run: SuggestionRun) -> None:
        """Raise RuntimeError unless the loaded detector, schema and attribute model are the
        ones *run* records."""
        if self._detector is None or self._config is None:
            raise RuntimeError(f"Run {run_id} needs its detector and schema loaded")
        info = self._detector.get_model_info()
        if ((run.model["key"], run.model["revision"]) != (info.key, info.revision)
                or run.config["sha256"] != self._config.sha256
                or run.attributes != self._attribute_record(run.channel)):
            raise RuntimeError(f"Run {run_id} was begun with another detector, attribute model or schema: "
                               "begin a new run")

    def _guess_attributes(
        self, image: np.ndarray, channel: str, boxes: Sequence[Tuple[str, BBox, Mapping[str, Any]]],
    ) -> List[Dict[str, AttributeGuess]]:
        """The attribute values the attribute model suggests for each box (class id, bbox,
        current attributes), in order: for the attributes of its class that the schema
        suggests on *channel* (_attribute_rules), only those the box has no value for, and
        only when the box is at least ``min_height`` pixels high; a value is kept when its
        probability reaches ``min_probability``. All empty without an attribute model."""
        rules = self._attribute_rules(channel)
        image_height = image.shape[0]
        queries = []  # (index of the box, its attributes to classify)
        for index, (class_id, bbox, current) in enumerate(boxes):
            wanted = {name: rule for name, rule in rules.get(class_id, {}).items()
                      if current.get(name) is None and bbox[3] * image_height >= rule.min_height}
            if wanted:
                queries.append((index, wanted))
        guesses: List[Dict[str, AttributeGuess]] = [{} for _ in boxes]
        if not queries:
            return guesses
        results = self._attribute_model.classify(image, channel, [(boxes[i][1], wanted) for i, wanted in queries])
        for (index, wanted), result in zip(queries, results):
            guesses[index] = {name: guess for name, guess in result.items()
                              if guess.probability >= wanted[name].min_probability}
        return guesses

    def has_attributes_to_suggest(self, image_base: str, channel: str) -> bool:
        """True when a label of the image channel has no value for an attribute the schema
        suggests on *channel* (its height is not checked); False without an attribute model
        or when the label file cannot be read (logged by LabelStorage)."""
        return self._missing_attributes(self.annotations(image_base, channel), channel)

    def _missing_attributes(self, annotations: Sequence[Annotation], channel: str) -> bool:
        """True when one of *annotations* lacks a value for an attribute the schema suggests
        on *channel* (_attribute_rules)."""
        rules = self._attribute_rules(channel)
        return any(ann.attributes.get(name) is None
                   for ann in annotations for name in rules.get(ann.class_id, {}))

    def suggest_label_attributes(self, image_base: str, channel: str) -> int:
        """Fill the empty attributes of an image channel's labels that the attribute model
        suggests (_guess_attributes); return how many labels changed (one write).

        A value a person or a machine already set is never changed. The filled keys join
        ``suggested_attrs`` (unconfirmed until a person reviews them), and each changed
        label gets a ``modified`` stamp (origin attribute-model) and
        ``provenance.attributes``: the model, each value it suggested with its probability,
        and when (added to what it had from the same model and weights, else replacing it).

        The model runs on the labels as read first, outside the file's lock; the values
        are then written through LabelStorage.update, which reads the file again: a label
        a person removed, moved or gave another class meanwhile gets nothing, and their
        change is kept. The image is read only when a label has an attribute to fill.
        Boxes and classes do not change, so suggestion coverage stays as it is.

        Raises:
            RuntimeError: no attribute model or schema.
            ValueError: the image cannot be read.
            LabelFileError: the label file cannot be read (nothing is written).
        """
        if self._attribute_model is None or self._config is None:
            raise RuntimeError("Suggesting attributes needs an attribute model and a label schema")
        storage, local_base = self._route(image_base)
        annotations = list(storage.load(channel, local_base).annotations)
        if not self._missing_attributes(annotations, channel):
            return 0
        image = self._source.read_image(image_base, channel)
        if image is None:
            raise ValueError(f"No readable {channel} image for {image_base}")
        guesses = self._guess_attributes(image, channel, [(a.class_id, a.bbox, a.attributes) for a in annotations])
        # What each label was when the model saw it, and what it suggested for it
        proposed = {ann.annotation_id: ((ann.class_id, tuple(ann.bbox)), guess)
                    for ann, guess in zip(annotations, guesses) if guess}
        if not proposed:
            return 0
        record, at = self._attribute_model.record(), now_iso()
        changed: List[int] = []

        def apply(labels: ImageLabels) -> bool:
            for ann in labels.annotations:
                seen, guess = proposed.get(ann.annotation_id, (None, None))
                if guess is None or seen != (ann.class_id, tuple(ann.bbox)):
                    continue  # removed, moved or reclassified since the model saw it
                filled = {name: g for name, g in guess.items() if ann.attributes.get(name) is None}
                if not filled:
                    continue
                ann.attributes.update({name: g.value for name, g in filled.items()})
                ann.suggested_attrs = sorted(set(ann.suggested_attrs) | set(filled))
                previous = ann.provenance.attributes
                same_model = previous is not None and (previous.model.get("key"), previous.model.get("revision")) \
                    == (record["key"], record["revision"])
                values = dict(previous.values) if same_model else {}
                scores = dict(previous.scores) if same_model else {}
                values.update({name: g.value for name, g in filled.items()})
                scores.update({name: g.probability for name, g in filled.items()})
                ann.provenance.attributes = AttributeOrigin(model=dict(record), values=values, scores=scores, at=at)
                ann.provenance.modified = stamp(ORIGIN_ATTRIBUTE_MODEL)
                changed.append(ann.annotation_id)
            return bool(changed)

        storage.update(channel, local_base, apply)
        if changed:
            log_debug(f"Attributes suggested for {len(changed)} label(s) of {channel}:{image_base}", "LABELS")
        return len(changed)

    # =========================================================================
    # Statistics
    # =========================================================================

    def summary(self, *, force: bool = False) -> Dict[str, Any]:
        """Label summary of the open dataset or collection; {} when nothing is open.

        Each dataset's summary comes from its ``.labels_summary_cache.yaml`` or is
        derived from the label files (get_labels_summary); a collection merges its
        children's. Pass *force=True* to derive again from the label files.
        """
        if self._root is None:
            return {}
        return summarize_datasets(
            [storage.dataset_path for storage in self._storages.values()],
            config_path=self._config_path,
            force=force,
        )
