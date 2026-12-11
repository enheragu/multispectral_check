"""Label schema types and dataclasses for multispectral annotation system.

This module defines the core types for the labeling system:
- LabelConfig: Schema configuration loaded from YAML
- ClassDefinition: Definition of a labelable class with attributes
- AttributeDefinition: Definition of an attribute (enum, bool, float)
- Annotation: A single annotation on an image
- LabelProvenance / SuggestionOrigin: Where an annotation came from
- ImageLabels: All annotations for one image file
- Suggestion / ChannelSuggestions / ImageSuggestions: Detector output kept
  for review (one file per image, both channels inside)
- SuggestionRun: One autolabel run, the record that suggestions and accepted
  labels cite

Follows DESIGN_PHILOSOPHY.md:
- YAML-compatible types (list, dict, primitives)
- Single Source of Truth: derived data (projected labels) NOT stored
- Clean separation: schema config vs runtime annotations

Labels config resolution (resolve_labels_config), the single rule for every caller:
    1. the first ``labels_config.yaml`` found walking up from the dataset
       (the workspace copy of the schema),
    2. the schema the user chose, if it still exists,
    3. the repo default schema (``config/labels_multispectral_dataset.yaml``).
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import yaml
from common.log_utils import log_warning
from common.yaml_utils import copy_yaml
from config import get_config

from backend.dataset_layout import CHANNEL_DIR_NAMES

from .bbox_transform import BBox
from .detection.grounding_dino import GroundingDinoDetector


# =============================================================================
# Attribute Types
# =============================================================================

class AttributeType(Enum):
    """Types of attributes that can be defined for a class."""
    ENUM = "enum"
    BOOL = "bool"
    FLOAT = "float"


# Annotation fields, never schema attributes. Schemas up to 1.1.0 declared them as
# universal attributes: LabelConfig leaves them out when it loads a schema, so no
# field is built for them and no label is saved with them as attributes.
RESERVED_ATTRIBUTE_NAMES = frozenset({"source", "confidence"})

# Keys of an attribute's ``suggest`` block (AttributeSuggestion).
_SUGGEST_KEYS = ("phrases", "channels", "min_probability", "min_height")


@dataclass(frozen=True)
class AttributeSuggestion:
    """How the attribute model suggests an enum attribute: its ``suggest`` block in the schema.

    The model compares the crop of a box with one phrase per option and suggests the most
    likely option when its probability reaches *min_probability* and the box is at least
    *min_height* pixels high in the original image. A suggested value stays unconfirmed
    (``suggested_attrs``) until a person reviews it, and only an empty attribute is filled.

    Attributes:
        phrases: Option -> text the crop is compared with (two or more options; an option
            without a phrase is never suggested).
        channels: Channels it is suggested on.
        min_probability: Lowest probability of the most likely option, in (0, 1].
        min_height: Lowest box height, in pixels of the original image.
    """
    phrases: Dict[str, str]
    channels: Tuple[str, ...]
    min_probability: float
    min_height: int = 0

    @classmethod
    def from_dict(cls, data: Any, options: Sequence[str]) -> "AttributeSuggestion":
        """The ``suggest`` block of an enum attribute with *options*.

        Raises:
            ValueError: naming what is malformed: an unknown key, ``phrases`` not a mapping
                of two or more options to a text, ``channels`` not a list of channel names,
                ``min_probability`` not in (0, 1], ``min_height`` not a non-negative integer.
        """
        _require_mapping(data, "suggest")
        unknown = set(data) - set(_SUGGEST_KEYS)
        if unknown:
            raise ValueError(f"suggest: unknown key(s) {', '.join(sorted(map(str, unknown)))} "
                             f"(expected {', '.join(_SUGGEST_KEYS)})")
        phrases = data.get("phrases")
        if (not isinstance(phrases, dict) or len(phrases) < 2
                or not all(key in options and isinstance(text, str) and text.strip()
                           for key, text in phrases.items())):
            raise ValueError(f"suggest: phrases must map two or more options "
                             f"({', '.join(options)}) to a text, not {phrases!r}")
        channels = data.get("channels")
        if (not isinstance(channels, list) or not channels
                or not all(channel in CHANNEL_DIR_NAMES for channel in channels)):
            raise ValueError(f"suggest: channels must be a list of channels "
                             f"({', '.join(CHANNEL_DIR_NAMES)}), not {channels!r}")
        min_probability = data.get("min_probability")
        if not _is_number(min_probability) or not 0 < min_probability <= 1:
            raise ValueError(f"suggest: min_probability must be a number in (0, 1], not {min_probability!r}")
        min_height = data.get("min_height", 0)
        if not isinstance(min_height, int) or isinstance(min_height, bool) or min_height < 0:
            raise ValueError(f"suggest: min_height must be a whole number of pixels >= 0, not {min_height!r}")
        return cls(
            phrases={key: text.strip() for key, text in phrases.items()},
            channels=tuple(dict.fromkeys(channels)),
            min_probability=float(min_probability),
            min_height=min_height,
        )


@dataclass
class AttributeDefinition:
    """Definition of a class attribute from the schema.

    Attributes:
        name: Attribute name (e.g., "role", "state")
        attr_type: Type of attribute (enum, bool, float)
        options: For enum type, list of valid options
        range: For float type, [min, max] range
        description: Optional description
        suggest: How the attribute model suggests it (enum only); None: never suggested
    """
    name: str
    attr_type: AttributeType
    options: Optional[List[str]] = None
    range: Optional[Tuple[float, float]] = None
    description: Optional[str] = None
    suggest: Optional[AttributeSuggestion] = None

    def validate_value(self, value: Any) -> bool:
        """Check if a value is valid for this attribute."""
        if value is None:
            return True  # None means "not set"

        if self.attr_type == AttributeType.ENUM:
            return self.options is not None and value in self.options
        elif self.attr_type == AttributeType.BOOL:
            return isinstance(value, bool)
        elif self.attr_type == AttributeType.FLOAT:
            if not isinstance(value, (int, float)):
                return False
            if self.range:
                return self.range[0] <= float(value) <= self.range[1]
            return True
        return False

    @classmethod
    def from_dict(cls, name: str, data: Dict[str, Any]) -> "AttributeDefinition":
        """Create from YAML dict.

        Raises:
            ValueError: naming the attribute and what is malformed (not a mapping, an
                unknown ``type``, ``options`` not a list, ``range`` not two numbers, a
                ``suggest`` block on an attribute that is not an enum with options, or a
                malformed one, AttributeSuggestion.from_dict).
        """
        _require_mapping(data, f"attribute {name!r}")
        try:
            attr_type = AttributeType(data.get("type", "enum"))
        except ValueError:
            raise ValueError(f"attribute {name!r}: unknown type {data.get('type')!r} "
                             f"({', '.join(t.value for t in AttributeType)})") from None
        options = data.get("options")
        if options is not None and not isinstance(options, list):
            raise ValueError(f"attribute {name!r}: options must be a list, not {_kind(options)}")
        raw_range = data.get("range")
        if raw_range is not None and not (
                isinstance(raw_range, list) and len(raw_range) == 2 and all(_is_number(v) for v in raw_range)):
            raise ValueError(f"attribute {name!r}: range must be two numbers [min, max], not {raw_range!r}")
        suggest = None
        if data.get("suggest") is not None:
            if attr_type != AttributeType.ENUM or not options:
                raise ValueError(f"attribute {name!r}: suggest needs an enum attribute with options")
            try:
                suggest = AttributeSuggestion.from_dict(data["suggest"], options)
            except ValueError as exc:
                raise ValueError(f"attribute {name!r}: {exc}") from None
        return cls(
            name=name,
            attr_type=attr_type,
            options=options,
            range=(float(raw_range[0]), float(raw_range[1])) if raw_range is not None else None,
            description=data.get("description"),
            suggest=suggest,
        )


# =============================================================================
# Class Definition
# =============================================================================

def _kind(value: Any) -> str:
    """Name of *value*'s YAML kind, for the messages of a malformed schema."""
    return {dict: "a mapping", list: "a list", str: "a string", type(None): "empty"}.get(
        type(value), type(value).__name__)


def _is_number(value: Any) -> bool:
    """True for an int or a float (a YAML bool is not a number)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_min_confidence(value: Any) -> Dict[str, float]:
    """A class's ``min_confidence`` as channel -> score: one number applies to every channel,
    a mapping gives it per channel (a channel left out uses the detector default).

    Raises:
        ValueError: neither a number nor a non-empty mapping of channel names to numbers.
    """
    if value is None:
        return {}
    if _is_number(value):
        return {channel: float(value) for channel in CHANNEL_DIR_NAMES}
    if (isinstance(value, dict) and value
            and all(key in CHANNEL_DIR_NAMES and _is_number(score) for key, score in value.items())):
        return {key: float(score) for key, score in value.items()}
    raise ValueError(f"min_confidence must be a number or a mapping of channel "
                     f"({', '.join(CHANNEL_DIR_NAMES)}) to number, not {value!r}")


def _require_mapping(value: Any, what: str) -> Dict[str, Any]:
    """*value*, when it is a mapping; else ValueError naming *what*."""
    if not isinstance(value, dict):
        raise ValueError(f"{what} must be a mapping, not {_kind(value)}")
    return value


def _optional_mapping(data: Dict[str, Any], key: str, what: str) -> Dict[str, Any]:
    """``data[key]`` when it is a mapping, {} when absent or empty; else ValueError."""
    value = data.get(key)
    return {} if value is None else _require_mapping(value, what)


def _schema_attributes(data: Dict[str, Any], key: str) -> Dict[str, AttributeDefinition]:
    """The attribute definitions under ``data[key]``, the reserved annotation fields
    (RESERVED_ATTRIBUTE_NAMES) left out.

    Raises:
        ValueError: ``data[key]`` is not a mapping, or an attribute is malformed.
    """
    return {
        attr_name: AttributeDefinition.from_dict(attr_name, attr_data)
        for attr_name, attr_data in _optional_mapping(data, key, key).items()
        if attr_name not in RESERVED_ATTRIBUTE_NAMES
    }


def _parse_prompt(raw: Any) -> Optional[List[str]]:
    """Normalise a class ``prompt`` entry: list of phrases or ``"a . b"`` string."""
    if raw is None:
        return None
    if not isinstance(raw, (str, list)):
        raise ValueError(f"prompt must be a list of phrases or a string, not {_kind(raw)}")
    if isinstance(raw, list) and not all(isinstance(p, str) for p in raw):
        raise ValueError("prompt phrases must be strings")
    parts = raw.split(".") if isinstance(raw, str) else raw
    return [p.strip() for p in parts if p.strip()]


@dataclass
class ClassDefinition:
    """Definition of a labelable class from the schema.

    Attributes:
        id: Unique numeric ID for the class (use class_id property)
        name: Human-readable name (e.g., "person", "car")
        group: Logical group ("dynamic" or "infrastructure")
        description: Optional description
        aliases: Alternative names for matching (e.g., ["pedestrian"] for person)
        attributes: Dict of attribute name -> AttributeDefinition
        min_confidence: Per-class minimum detection score, by channel (channel -> score).
            The YAML gives one number for every channel or one per channel
            (``{visible: 0.35, lwir: 0.45}``). Detections below it are discarded; a
            channel without one uses the detector's default (min_confidence_for).
        prompt: Exact phrases sent to open-vocabulary detectors (Grounding DINO).
            When *None*, the phrases are derived from name, aliases and sub-type
            attributes.  An empty list keeps the class out of auto-detection
            (manual labelling only).
    """
    id: int
    name: str
    group: str = "dynamic"
    description: Optional[str] = None
    aliases: List[str] = field(default_factory=list)
    attributes: Dict[str, AttributeDefinition] = field(default_factory=dict)
    min_confidence: Dict[str, float] = field(default_factory=dict)
    prompt: Optional[List[str]] = None

    @property
    def class_id(self) -> str:
        """Alias for id to match Annotation.class_id naming - always string."""
        return str(self.id)

    def min_confidence_for(self, channel: str) -> Optional[float]:
        """The class's minimum detection score on *channel*, or None (the detector default applies)."""
        return self.min_confidence.get(channel)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ClassDefinition":
        """Create from YAML dict.

        Raises:
            ValueError: naming what is malformed: not a mapping, ``id`` missing or not an
                integer, ``name`` missing or not a string, ``aliases`` not a list of
                strings, ``min_confidence`` not a number or a mapping of channel to number,
                a malformed ``prompt`` or attribute.
        """
        _require_mapping(data, "a class")
        class_id = data.get("id")
        if not isinstance(class_id, int) or isinstance(class_id, bool):
            raise ValueError("a class needs an integer 'id'" if class_id is None
                             else f"class id must be an integer, not {class_id!r}")
        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"class {class_id} needs a 'name' (a string)")
        try:
            aliases = data.get("aliases") or []
            if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
                raise ValueError(f"aliases must be a list of strings, not {aliases!r}")
            min_confidence = _parse_min_confidence(data.get("min_confidence"))
            attrs = _schema_attributes(data, "attributes")
            prompt = _parse_prompt(data.get("prompt"))
        except ValueError as exc:
            raise ValueError(f"class {class_id} ({name}): {exc}") from None

        return cls(
            id=class_id,
            name=name,
            group=data.get("group", "dynamic"),
            description=data.get("description"),
            aliases=aliases,
            attributes=attrs,
            min_confidence=min_confidence,
            prompt=prompt,
        )


# =============================================================================
# Label Configuration (Schema)
# =============================================================================

@dataclass
class LabelConfig:
    """Complete labeling schema configuration.

    Loaded from YAML config file. Defines available classes, their attributes,
    and universal attributes that apply to all annotations. The annotation fields
    in RESERVED_ATTRIBUTE_NAMES are never attributes, even where an older schema
    declares them.

    Attributes:
        schema_version: Version string for migration support
        dataset_meta: Metadata about the dataset schema
        universal_attrs: Attributes that apply to ALL annotations
        classes: Dict of class_id (str) -> ClassDefinition
        source_path: File the schema was loaded from (None when built in code)
        sha256: Hex digest of that file's bytes, identifies the exact schema used
    """
    schema_version: str
    dataset_meta: Dict[str, Any]
    universal_attrs: Dict[str, AttributeDefinition]
    classes: Dict[str, ClassDefinition]
    source_path: Optional[Path] = None
    sha256: Optional[str] = None

    @classmethod
    def from_yaml(cls, path: Path) -> "LabelConfig":
        """Load configuration from YAML file.

        Supports two formats:
        1. Full schema format (classes: [{id, name, ...}])
        2. COCO/YOLOv8 format (names: {id: name})

        Raises:
            ValueError: ``Invalid label config <path>: <problem>`` for a file that
                cannot be read or parsed, a malformed structure (a class without an
                integer ``id`` or a ``name``, a value of the wrong type, two classes
                with one id), or a prompt phrase shared by two classes. Every caller
                reports this one message.
        """
        path = Path(path)
        # Parse and hash the same bytes, so sha256 always matches the schema loaded
        try:
            raw = path.read_bytes()
            try:
                data = yaml.load(raw, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
            except yaml.YAMLError as exc:
                raise ValueError(f"not valid YAML: {exc}") from exc
            if not data:
                raise ValueError("the file is empty")
            config = cls._from_mapping(_require_mapping(data, "the file"), path, raw)
            config.check_prompt_phrases()
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid label config {path}: {exc}") from exc
        return config

    @classmethod
    def _from_mapping(cls, data: Dict[str, Any], path: Path, raw: bytes) -> "LabelConfig":
        """The schema the parsed *data* of *path* (bytes *raw*) holds.

        Raises:
            ValueError: naming what is malformed (from_yaml adds the file).
        """
        universal = _schema_attributes(data, "universal_attrs")

        # Parse classes - support both formats
        classes: Dict[str, ClassDefinition] = {}
        definitions: List[ClassDefinition] = []

        # Format 1: Full schema with classes list
        if data.get("classes"):
            if not isinstance(data["classes"], list):
                raise ValueError(f"classes must be a list, not {_kind(data['classes'])}")
            for index, class_data in enumerate(data["classes"], start=1):
                try:
                    definitions.append(ClassDefinition.from_dict(class_data))
                except ValueError as exc:
                    raise ValueError(f"class #{index}: {exc}") from None

        # Format 2: COCO/YOLOv8 format with names dict
        elif data.get("names") is not None:
            for id_key, name in _require_mapping(data["names"], "names").items():
                if isinstance(id_key, bool) or not str(id_key).isdigit():
                    raise ValueError(f"names: class id {id_key!r} is not a non-negative integer")
                definitions.append(ClassDefinition(id=int(id_key), name=str(name), group="dynamic"))

        for class_def in definitions:
            if class_def.class_id in classes:
                raise ValueError(f"class id {class_def.id} is used by two classes")
            classes[class_def.class_id] = class_def

        return cls(
            schema_version=data.get("schema_version", "1.0.0"),
            dataset_meta=_optional_mapping(data, "dataset_meta", "dataset_meta"),
            universal_attrs=universal,
            classes=classes,
            source_path=path,
            sha256=hashlib.sha256(raw).hexdigest(),
        )

    def record(self) -> Dict[str, Any]:
        """Which schema this is, as provenance records it (autolabel runs, exports): its
        file name, ``schema_version`` and ``sha256``."""
        return {
            "file": self.source_path.name if self.source_path else None,
            "schema_version": self.schema_version,
            "sha256": self.sha256,
        }

    def suggested_attributes(self, channel: str) -> Dict[str, Dict[str, AttributeSuggestion]]:
        """The attributes the attribute model suggests on *channel*, per class id: the
        universal and class attributes whose ``suggest`` lists the channel (a class with
        none is left out)."""
        suggested: Dict[str, Dict[str, AttributeSuggestion]] = {}
        for class_id, class_def in self.classes.items():
            definitions = {**self.universal_attrs, **class_def.attributes}
            rules = {name: d.suggest for name, d in definitions.items()
                     if d.suggest is not None and channel in d.suggest.channels}
            if rules:
                suggested[class_id] = rules
        return suggested

    def check_prompt_phrases(self) -> None:
        """Check that every detector prompt phrase belongs to one class.

        The phrases are the ones Grounding DINO is prompted with (an explicit
        ``prompt``, else those derived from names, aliases and sub-types): a
        phrase shared by two classes could not tell which class a box is.

        Raises:
            ValueError: naming the phrase and the classes that share it.
        """
        GroundingDinoDetector.build_prompt_index(
            GroundingDinoDetector.build_prompts_from_config(self),
            {c.id: c.name for c in self.classes.values()},
        )

    def class_choices(self) -> List[str]:
        """Class choices for a UI list: ``"id: name"``, ordered by id."""
        return [f"{c.class_id}: {c.name}" for c in sorted(self.classes.values(), key=lambda c: c.id)]

    def resolve_class(self, value: str) -> Optional[str]:
        """Class id that a user input names, or None when no class matches.

        Accepts an id (``"1"``), a choice (``"1: person"``), a class name or an
        alias, names compared case-insensitively.
        """
        value = value.strip()
        if not value:
            return None
        # "id: name" format
        if ":" in value:
            leading = value.split(":", 1)[0].strip()
            if leading in self.classes:
                return leading
        if value in self.classes:
            return value
        lowered = value.lower()
        for cls_id, cls_def in self.classes.items():
            if cls_def.name.lower() == lowered or any(a.lower() == lowered for a in cls_def.aliases):
                return cls_id
        return None


# =============================================================================
# Label Configuration Resolution
# =============================================================================

def resolve_labels_config(start: Path, preferred: Optional[Path] = None) -> Optional[Path]:
    """Return the label schema file that applies to the dataset at *start*.

    Order: the first ``labels_config.yaml`` walking up from *start* (at most
    ``labels_config_search_levels`` folders), then *preferred* if it exists,
    then the repo default schema. Returns None only when none of them exists.

    The walk follows the path as written, not its symlink target, so a dataset
    linked into a workspace collection finds that workspace's copy.
    """
    cfg = get_config()
    current = Path(os.path.abspath(start))
    for _ in range(cfg.labels_config_search_levels):
        candidate = current / cfg.labels_config_filename
        if candidate.is_file():
            return candidate
        if current.parent == current:
            break
        current = current.parent
    if preferred is not None and Path(preferred).is_file():
        return Path(preferred)
    if cfg.default_labels_schema_path.is_file():
        return cfg.default_labels_schema_path
    return None


def install_workspace_labels_config(source: Path, workspace_dir: Path) -> Optional[Path]:
    """Copy *source* to the workspace root as ``labels_config.yaml``; return the copy, or None
    when it could not be copied (logged): the workspace copy is then left as it was.

    Every dataset of the workspace reads that copy (resolve_labels_config), so it is replaced
    atomically (copy_yaml): never left half written by a full disk or a crash.
    """
    target = Path(workspace_dir) / get_config().labels_config_filename
    try:
        if target.exists() and Path(source).exists() and os.path.samefile(source, target):
            return target  # the workspace copy itself was chosen: nothing to copy
    except OSError as exc:
        log_warning(f"Cannot compare {source} with {target}: {exc}", "LABELS")
        return None
    return target if copy_yaml(source, target) else None


# =============================================================================
# Annotation Source (per-annotation tracking)
# =============================================================================

class AnnotationSource(Enum):
    """Source/origin of an annotation (a label: every one was validated by a person).

    Values:
        REVIEWED: A detector suggestion a person accepted (possibly edited)
        MANUAL: Manually created from scratch (user drew the bbox)

    Detector output is not an annotation: it is kept as a Suggestion until a
    person accepts it (LabelService.accept), which creates a REVIEWED annotation.
    """
    REVIEWED = "reviewed"   # Accepted from a suggestion
    MANUAL = "manual"       # Hand-labeled from scratch


# The label sources (AnnotationSource values), in order: the vocabulary of the label files'
# ``source``, which the label summary counts under by_source and exports record.
LABEL_SOURCES = tuple(source.value for source in AnnotationSource)


# =============================================================================
# Provenance
# =============================================================================

def _without_none(values: Dict[str, Any]) -> Dict[str, Any]:
    """Drop unset (None) entries so the YAML only carries known values."""
    return {k: v for k, v in values.items() if v is not None}


@dataclass
class SuggestionOrigin:
    """The machine suggestion an annotation came from.

    Kept with the label so it stays traceable after the suggestions are
    cleared or the dataset is exported.

    Attributes:
        model: Detector that proposed it: the run's model key (``ModelInfo.key``);
            labels migrated from versions up to 0.11.2 keep the detector name they stored
        model_id: HuggingFace id or weights path
        model_revision: Exact weights snapshot (commit hash or weights sha256 prefix)
        runtime: Inference library and version (``"transformers 5.3.0"``)
        score: Detection score [0,1]
        phrase: Text the model matched (prompt phrase or model class name)
        run: Id of the autolabel run that produced the suggestion
        generated: When and with which app version the suggestion was generated
        config: Label schema the run used
        review: How the suggestion was reviewed (e.g. ``"accepted"``)
    """
    model: str
    model_id: Optional[str]
    model_revision: Optional[str]
    runtime: Optional[str]
    score: float
    phrase: Optional[str]
    run: Optional[str] = None
    generated: Optional[Dict[str, Any]] = None
    config: Optional[Dict[str, Any]] = None
    review: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to YAML-compatible dict (unset fields omitted)."""
        return _without_none({
            "model": self.model,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "runtime": self.runtime,
            "score": float(self.score),
            "phrase": self.phrase,
            "run": self.run,
            "generated": dict(self.generated) if self.generated else None,
            "config": dict(self.config) if self.config else None,
            "review": self.review,
        })

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SuggestionOrigin":
        """Create from YAML dict."""
        return cls(
            model=str(data["model"]),
            model_id=data.get("model_id"),
            model_revision=data.get("model_revision"),
            runtime=data.get("runtime"),
            score=float(data["score"]),
            phrase=data.get("phrase"),
            run=data.get("run"),
            generated=data.get("generated"),
            config=data.get("config"),
            review=data.get("review"),
        )


@dataclass
class AttributeOrigin:
    """The attribute model that suggested some of an annotation's attribute values.

    Written when a suggestion with suggested values is accepted, and when "Suggest
    attributes for labels" fills a label (LabelService.suggest_label_attributes). It keeps
    what the model proposed even after a person changes a value.

    Attributes:
        model: The model (``key``, ``id``, ``revision``, ``runtime``), as an autolabel run
            records it
        values: Attribute -> the value the model suggested (the label may hold another
            one since, if a person changed it)
        scores: Attribute -> probability of that value
        at: When it last suggested a value (the run's start, for a suggestion's values)
    """
    model: Dict[str, Optional[str]]
    values: Dict[str, Any]
    scores: Dict[str, float]
    at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to YAML-compatible dict (unset fields omitted)."""
        return _without_none({
            "model": dict(self.model),
            "values": dict(self.values),
            "scores": {key: float(value) for key, value in self.scores.items()},
            "at": self.at,
        })

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AttributeOrigin":
        """Create from YAML dict."""
        return cls(
            model=dict(data["model"]),
            values=dict(data.get("values") or {}),
            scores={str(key): float(value) for key, value in (data.get("scores") or {}).items()},
            at=data.get("at"),
        )


@dataclass
class LabelProvenance:
    """Who created and last modified an annotation, and the suggestion behind it.

    Attributes:
        created: Stamp of the creation (``{at, by, app_version, origin}``)
        modified: Stamp of the last modification, same shape
        suggestion: Machine suggestion the annotation came from, if any
        attributes: Attribute model that suggested some of its attribute values, if any
    """
    created: Optional[Dict[str, Any]] = None
    modified: Optional[Dict[str, Any]] = None
    suggestion: Optional[SuggestionOrigin] = None
    attributes: Optional[AttributeOrigin] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to YAML-compatible dict (empty when nothing is known)."""
        return _without_none({
            "created": dict(self.created) if self.created else None,
            "modified": dict(self.modified) if self.modified else None,
            "suggestion": self.suggestion.to_dict() if self.suggestion else None,
            "attributes": self.attributes.to_dict() if self.attributes else None,
        })

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LabelProvenance":
        """Create from YAML dict."""
        suggestion = data.get("suggestion")
        attributes = data.get("attributes")
        return cls(
            created=data.get("created"),
            modified=data.get("modified"),
            suggestion=SuggestionOrigin.from_dict(suggestion) if suggestion else None,
            attributes=AttributeOrigin.from_dict(attributes) if attributes else None,
        )


# Detection metadata that versions up to 0.11.2 stored as annotation attributes.
_LEGACY_DETECTION_ATTRS = ("model", "model_version", "raw_label", "confidence",
                           "source_models", "multi_model")
# The legacy attributes that only a detector wrote: a suggestion is migrated only
# when one of them is present (a score alone is no evidence of a detection).
_LEGACY_DETECTOR_ATTRS = ("model", "model_version", "raw_label")
# Model name recorded for a legacy suggestion whose detector was not stored.
_UNKNOWN_MODEL = "unknown"


def _migrate_legacy_fields(data: Dict[str, Any]) -> Dict[str, Any]:
    """Return *data* (an annotation dict read from disk) in the current format.

    Versions up to 0.11.2 stored detection metadata as attributes (``model``,
    ``model_version``, ``raw_label``, ``confidence``, ``source_models``,
    ``multi_model``), a top-level ``confidence``, and the keys filled by
    attribute propagation as the ``_propagated_attrs`` attribute. They move to
    ``provenance.suggestion`` (model, runtime = model_version, phrase = raw_label,
    score = confidence; the ensemble's per-box ``source_models``/``multi_model``
    have no place there and are dropped) and to ``suggested_attrs``, so
    ``attributes`` holds schema attributes only. No dates are invented: old
    labels keep no created/modified stamp. The old propagator also copied a
    neighbour's ``raw_label``/``confidence``/``source_models``/``multi_model``
    onto other boxes (listed in ``_propagated_attrs``); those copies are dropped
    and never become this box's suggestion, so a hand-drawn box gets no machine
    origin. ``suggested_attrs`` keeps only keys still present in ``attributes``.
    A suggestion is built only from a box's own detector metadata (``model``,
    ``model_version`` or ``raw_label``): a ``confidence`` without them, like the
    ``confidence``/``source`` attributes that 0.12.0 saved on hand-drawn boxes
    with a schema declaring them (RESERVED_ATTRIBUTE_NAMES), is dropped.
    Already migrated data comes back unchanged (idempotent); *data* itself is
    never modified.

    Exists only so files labelled with older versions keep loading. Remove it
    after 0.13, once deployed datasets were re-saved (DESIGN_PHILOSOPHY §12, no
    legacy paths).
    """
    attrs = dict(data.get("attributes") or {})
    propagated = attrs.pop("_propagated_attrs", None)
    # Detection keys listed in _propagated_attrs are copies of a neighbour's
    # metadata (the old propagator skipped only model/model_version), not this
    # box's own detection: drop them and never build a suggestion from them.
    copied = set(propagated or ()) & set(_LEGACY_DETECTION_ATTRS)
    legacy = {k: attrs.pop(k) for k in _LEGACY_DETECTION_ATTRS if k in attrs}
    for key in copied:
        legacy.pop(key, None)
    # `confidence` is already taken above as legacy detection metadata; this catches a stray `source`.
    reserved = [k for k in RESERVED_ATTRIBUTE_NAMES if k in attrs]
    for key in reserved:
        del attrs[key]
    top_confidence = data.get("confidence")
    if not legacy and not copied and not reserved and top_confidence is None and propagated is None:
        return data

    out = {k: v for k, v in data.items() if k not in ("confidence", "attributes")}
    if attrs:
        out["attributes"] = attrs
    provenance = dict(data.get("provenance") or {})
    if not provenance.get("suggestion") and set(_LEGACY_DETECTOR_ATTRS) & set(legacy):
        score = legacy.get("confidence", top_confidence)
        provenance["suggestion"] = SuggestionOrigin(
            model=str(legacy.get("model", _UNKNOWN_MODEL)),
            model_id=None,
            model_revision=None,
            runtime=legacy.get("model_version"),
            # Older versions read a missing confidence as 1.0
            score=1.0 if score is None else float(score),
            phrase=legacy.get("raw_label"),
        ).to_dict()
    if provenance:
        out["provenance"] = provenance
    if propagated:
        # Only schema attributes still on the box can be pending confirmation
        suggested = (set(data.get("suggested_attrs") or []) | set(propagated)) & set(attrs)
        if suggested:
            out["suggested_attrs"] = sorted(suggested)
        else:
            out.pop("suggested_attrs", None)
    return out


# =============================================================================
# Annotation (Runtime)
# =============================================================================

@dataclass
class Annotation:
    """A single annotation on an image.

    Represents one labeled object with bounding box and attributes.
    Coordinates are ALWAYS relative to the original image file on disk.

    Attributes:
        class_id: ID of the class (references LabelConfig.classes) - string for flexibility
        bbox: Bounding box as [x_center, y_center, width, height] normalized [0,1]
        source: Origin of annotation (reviewed/manual)
        attributes: Schema attribute values (universal + class-specific) only
        annotation_id: Unique ID within the image (for editing)
        provenance: Creation/modification stamps and the suggestion it came from
        suggested_attrs: Attribute keys filled by a machine (detector inference
            or propagation) and not yet confirmed by a person
        attr_conflicts: Per attribute key, values a machine proposed that
            contradict the one set by a person (flagged, never applied)
    """
    class_id: str
    bbox: BBox  # (x_center, y_center, width, height)
    source: AnnotationSource = AnnotationSource.MANUAL
    attributes: Dict[str, Any] = field(default_factory=dict)
    annotation_id: Optional[int] = None  # Assigned when added to ImageLabels
    provenance: LabelProvenance = field(default_factory=LabelProvenance)
    suggested_attrs: List[str] = field(default_factory=list)
    attr_conflicts: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Guarantee class_id is always stored as str."""
        if not isinstance(self.class_id, str):
            self.class_id = str(self.class_id)

    @property
    def x_center(self) -> float:
        """X center coordinate [0,1]."""
        return self.bbox[0]

    @property
    def y_center(self) -> float:
        """Y center coordinate [0,1]."""
        return self.bbox[1]

    @property
    def width(self) -> float:
        """Width [0,1]."""
        return self.bbox[2]

    @property
    def height(self) -> float:
        """Height [0,1]."""
        return self.bbox[3]

    def open_conflicts(self) -> Dict[str, Dict[str, Any]]:
        """The attr_conflicts a person has not reviewed yet (the ⚠ ones).

        A conflict entry is ``{"value": <adjacent frame's value>, "from": <its base>}``;
        saving the edit dialog with the key shown adds ``"reviewed": True`` (LabelService.edit).
        """
        return {key: c for key, c in self.attr_conflicts.items() if not c.get("reviewed")}

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to YAML-compatible dict."""
        result: Dict[str, Any] = {
            "class_id": self.class_id,
            "bbox": [float(v) for v in self.bbox],
            "source": self.source.value,
        }
        if self.attributes:
            result["attributes"] = dict(self.attributes)
        if self.annotation_id is not None:
            result["id"] = self.annotation_id
        provenance = self.provenance.to_dict()
        if provenance:
            result["provenance"] = provenance
        if self.suggested_attrs:
            result["suggested_attrs"] = sorted(self.suggested_attrs)
        if self.attr_conflicts:
            result["attr_conflicts"] = {k: dict(v) for k, v in self.attr_conflicts.items()}
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Annotation":
        """Create from YAML dict (legacy fields migrated, see _migrate_legacy_fields).

        A missing ``source`` reads as manual (files from early versions); an
        unknown one (``auto`` included) raises ValueError.
        """
        data = _migrate_legacy_fields(data)
        source_str = data.get("source", AnnotationSource.MANUAL.value)
        try:
            source = AnnotationSource(source_str)
        except ValueError:
            raise ValueError(f"Unknown annotation source {source_str!r}") from None
        return cls(
            class_id=str(data["class_id"]),  # Ensure string
            bbox=tuple(data.get("bbox", [0, 0, 0, 0])),
            source=source,
            attributes=dict(data.get("attributes") or {}),
            annotation_id=data.get("id"),
            provenance=LabelProvenance.from_dict(data.get("provenance") or {}),
            suggested_attrs=list(data.get("suggested_attrs") or []),
            attr_conflicts={k: dict(v) for k, v in (data.get("attr_conflicts") or {}).items()},
        )


# =============================================================================
# Image Labels (Per-Image Container)
# =============================================================================

@dataclass
class ImageLabels:
    """All annotations for a single image file.

    Stored per dataset/channel (e.g., dataset/labels/visible/base_000123.yaml).
    Coordinates are ALWAYS relative to the original image file on disk.

    Each Annotation has its own `source` (reviewed/manual) - the source
    is tracked per-annotation, not per-image.

    Attributes:
        image_file: Image the labels belong to, relative to the dataset root
            (e.g., "visible/000123.png"); "" when unknown
        channel: "visible" or "lwir"
        annotations: List of Annotation objects
        next_id: Next annotation ID to assign. Persisted, so deleting the box
            with the highest ID never frees that ID for a later box.
        app_version: Header, app version of the last write (None in files
            written before the header existed)
        schema_version: Header, ``schema_version`` of the label schema used by
            the last write
        last_updated: Header, tz-aware ISO time of the last write
    """
    image_file: str
    channel: str  # "visible" | "lwir"
    annotations: List[Annotation] = field(default_factory=list)
    next_id: int = 1
    app_version: Optional[str] = None
    schema_version: Optional[str] = None
    last_updated: Optional[str] = None

    def add_annotation(self, annotation: Annotation) -> int:
        """Add annotation and assign ID. Returns the assigned ID."""
        annotation.annotation_id = self.next_id
        self.next_id += 1
        self.annotations.append(annotation)
        return annotation.annotation_id

    def remove_annotation(self, annotation_id: int) -> bool:
        """Remove annotation by ID. Returns True if found and removed."""
        for i, ann in enumerate(self.annotations):
            if ann.annotation_id == annotation_id:
                self.annotations.pop(i)
                return True
        return False

    def get_annotation(self, annotation_id: int) -> Optional[Annotation]:
        """Get annotation by ID."""
        for ann in self.annotations:
            if ann.annotation_id == annotation_id:
                return ann
        return None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to YAML-compatible dict (unset header fields omitted)."""
        return {
            **_without_none({
                "app_version": self.app_version,
                "schema_version": self.schema_version,
                "last_updated": self.last_updated,
            }),
            "image_file": self.image_file,
            "channel": self.channel,
            "next_id": self.next_id,
            "annotations": [ann.to_dict() for ann in self.annotations],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ImageLabels":
        """Create from YAML dict read from disk.

        Boxes without an id (files written by early versions) get one here, in
        file order after every id the file uses; the next write persists them.

        Raises:
            ValueError: a box has an unknown source (Annotation.from_dict).
        """
        annotations = [Annotation.from_dict(a) for a in data.get("annotations", [])]
        # Never reuse an id on disk
        max_id = max((a.annotation_id for a in annotations if a.annotation_id is not None), default=0)
        next_id = max(int(data.get("next_id", 1)), max_id + 1)
        for ann in annotations:
            if ann.annotation_id is None:
                ann.annotation_id = next_id
                next_id += 1
        return cls(
            image_file=data.get("image_file", ""),
            channel=data.get("channel", "visible"),
            annotations=annotations,
            next_id=next_id,
            app_version=data.get("app_version"),
            schema_version=data.get("schema_version"),
            last_updated=data.get("last_updated"),
        )

    def is_empty(self) -> bool:
        """Check if there are no annotations."""
        return len(self.annotations) == 0


# =============================================================================
# Suggestions (detector output kept for review)
# =============================================================================

class SuggestionStatus(Enum):
    """Review state of a suggestion.

    Values:
        PENDING: Waiting for a person to review it
        ACCEPTED: Accepted as it was; a label was created from it
        EDITED: Accepted after changes; a label was created from it
        REJECTED: Rejected by a person; remembered across runs
        COVERED: Overlaps a human label of the same class, or is a new detection of a
            suggestion whose label a person gave another class (see ``covers``)
    """
    PENDING = "pending"
    ACCEPTED = "accepted"
    EDITED = "edited"
    REJECTED = "rejected"
    COVERED = "covered"


# Statuses of a suggestion a label was made from.
PROMOTED_STATUSES = (SuggestionStatus.ACCEPTED, SuggestionStatus.EDITED)


# Key of the review counts (SuggestionStore.review_counts) for an accepted or edited
# suggestion whose label a person gave another class (Suggestion.is_reclassified): it is
# counted under this key, not under its status, since the suggested class was wrong.
REVIEW_RECLASSIFIED = "reclassified"


@dataclass
class Suggestion:
    """One box a detector proposed for one image channel.

    Coordinates are relative to the original image file, like Annotation.

    Attributes:
        suggestion_id: Unique id within the image channel
        class_id: Class it was assigned to (references LabelConfig.classes)
        bbox: [x_center, y_center, width, height] normalized [0,1]
        score: Detection score [0,1]
        phrase: Text the model matched (prompt phrase or model class name)
        attributes: Schema attribute values inferred for the box
        status: Review state
        covers: ``{label_id, iou}`` of the human label a COVERED suggestion is covered
            by (a label of its class, or the label of a reclassified suggestion it is a
            new detection of), with the IoU of the suggestion and that label's box
        label_id: Id of the label created from an ACCEPTED/EDITED suggestion
        run: Run of a rejection or a reclassified suggestion carried over from an
            older run (None when the suggestion belongs to the channel's current run)
        attribute_scores: Attribute -> probability of the value the attribute model
            suggested (its run's ``attributes`` model); empty when it suggested none
    """
    suggestion_id: int
    class_id: str
    bbox: BBox
    score: float
    phrase: Optional[str]
    attributes: Dict[str, Any]
    status: SuggestionStatus
    covers: Optional[Dict[str, Any]] = None
    label_id: Optional[int] = None
    run: Optional[str] = None
    attribute_scores: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Guarantee class_id is always stored as str."""
        if not isinstance(self.class_id, str):
            self.class_id = str(self.class_id)

    def is_reclassified(self, label_classes: Mapping[int, str]) -> bool:
        """True when a label was made from this suggestion (accepted or edited) and that
        label now has another class: a person said the box is not of the suggested class.

        Args:
            label_classes: Class id of each label of the image channel, by label id.
        """
        return (self.status in PROMOTED_STATUSES
                and self.label_id in label_classes and label_classes[self.label_id] != self.class_id)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to YAML-compatible dict (unset fields omitted)."""
        return _without_none({
            "id": self.suggestion_id,
            "class_id": self.class_id,
            "bbox": [float(v) for v in self.bbox],
            "score": float(self.score),
            "phrase": self.phrase,
            "attributes": dict(self.attributes) if self.attributes else None,
            "status": self.status.value,
            "covers": dict(self.covers) if self.covers else None,
            "label_id": self.label_id,
            "run": self.run,
            "attribute_scores": ({key: float(value) for key, value in self.attribute_scores.items()}
                                 if self.attribute_scores else None),
        })

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Suggestion":
        """Create from YAML dict; an unknown ``status`` raises ValueError."""
        try:
            status = SuggestionStatus(data["status"])
        except ValueError:
            raise ValueError(f"Unknown suggestion status {data['status']!r}") from None
        return cls(
            suggestion_id=int(data["id"]),
            class_id=str(data["class_id"]),
            bbox=tuple(float(v) for v in data["bbox"]),
            score=float(data["score"]),
            phrase=data.get("phrase"),
            attributes=dict(data.get("attributes") or {}),
            status=status,
            covers=dict(data["covers"]) if data.get("covers") else None,
            label_id=data.get("label_id"),
            run=data.get("run"),
            attribute_scores={str(key): float(value)
                              for key, value in (data.get("attribute_scores") or {}).items()},
        )


# Statuses a cleared channel may keep (SuggestionStore.clear): what a person reviewed.
_CLEARED_KEEPS = (SuggestionStatus.REJECTED, SuggestionStatus.ACCEPTED, SuggestionStatus.EDITED)


@dataclass
class ChannelSuggestions:
    """The suggestions of one image channel: the last run plus what a person reviewed.

    A channel whose run is None was not detected since its suggestions were cleared
    ("Clear suggestions…"): it holds only what that kept (rejections and suggestions
    whose label a person gave another class), each citing its own run, and counts as
    without suggestions (LabelService.has_suggestions), so the next run detects it
    again and what was kept still filters what it finds.

    Attributes:
        run: Id of the run that produced the current suggestions; None after a clear
        suggestions: Suggestions of that run, and the rejections and reclassified
            suggestions carried over (LabelService.suggest)
        next_id: Next suggestion id to assign; never reused, like ImageLabels.next_id
    """
    run: Optional[str]
    suggestions: List[Suggestion] = field(default_factory=list)
    next_id: int = 1

    def carried(self, suggestions: Iterable[Suggestion]) -> List[Suggestion]:
        """Copies of *suggestions* (of this channel) that cite their own run, to keep them
        when the channel's run is replaced (LabelService.suggest) or cleared
        (SuggestionStore.clear)."""
        return [replace(s, run=s.run or self.run) for s in suggestions]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to YAML-compatible dict."""
        return {
            "run": self.run,
            "next_id": self.next_id,
            "suggestions": [s.to_dict() for s in self.suggestions],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChannelSuggestions":
        """Create from YAML dict; ``next_id`` never goes below the ids present.

        Raises:
            ValueError: a cleared channel (``run`` null) holds something other than
                reviewed suggestions (rejected, accepted, edited) that cite their own run.
        """
        suggestions = [Suggestion.from_dict(s) for s in data.get("suggestions") or []]
        max_id = max((s.suggestion_id for s in suggestions), default=0)
        run = data["run"]
        if run is None and any(s.status not in _CLEARED_KEEPS or not s.run for s in suggestions):
            raise ValueError("A cleared channel (run null) may only hold reviewed suggestions with their own run")
        return cls(
            run=None if run is None else str(run),
            suggestions=suggestions,
            next_id=max(int(data["next_id"]), max_id + 1),
        )


@dataclass
class ImageSuggestions:
    """All suggestions of one image, both channels in one file.

    Stored as ``labels/suggestions/<base>.yaml`` with the channel names as
    top-level keys (never per-channel folders, so the suggestions folder can
    not look like a dataset).

    Attributes:
        base: Image base name (the file name, not stored inside it)
        channels: Channel ("visible" | "lwir") -> its suggestions
    """
    base: str
    channels: Dict[str, ChannelSuggestions] = field(default_factory=dict)

    def is_empty(self) -> bool:
        """True when no channel holds a suggestion."""
        return not any(ch.suggestions for ch in self.channels.values())

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to YAML-compatible dict (channel -> its suggestions)."""
        return {name: ch.to_dict() for name, ch in self.channels.items()}

    @classmethod
    def from_dict(cls, base: str, data: Dict[str, Any]) -> "ImageSuggestions":
        """Create from the YAML dict of *base*'s suggestion file."""
        return cls(
            base=base,
            channels={name: ChannelSuggestions.from_dict(ch) for name, ch in data.items()},
        )


# =============================================================================
# Autolabel Run (the record suggestions and accepted labels cite)
# =============================================================================

# Fields of SuggestionRun.model and SuggestionRun.attributes: factory key, model id
# (HuggingFace id or weights path), weights revision and inference runtime, as in
# detection.base.ModelInfo.
_RUN_MODEL_FIELDS = ("key", "id", "revision", "runtime")
# Fields of SuggestionRun.config: schema file name, its schema_version and sha256.
_RUN_CONFIG_FIELDS = ("file", "schema_version", "sha256")
# Fields of SuggestionRun.thresholds: the detector's default threshold and the per-class
# minimums of the schema on the run's channel (class id -> min_confidence_for(channel)), as
# LabelService.begin_run writes them.
_RUN_THRESHOLD_FIELDS = ("default", "classes")
# The image channels that are labelled (labels/<channel>/, suggestions per channel): the
# dataset's channels, dataset_layout.CHANNEL_DIR_NAMES.
LABEL_CHANNELS = CHANNEL_DIR_NAMES
# Values of SuggestionRun.scope: images without suggestions, images whose suggestions
# came from another model or schema (LabelService.is_outdated), or every image.
RUN_SCOPES = ("missing", "outdated", "all")


def _structured(name: str, data: Dict[str, Any], fields: Tuple[str, ...]) -> Dict[str, Any]:
    """*data* restricted to *fields* (missing ones None); an unknown key raises ValueError."""
    unknown = set(data) - set(fields)
    if unknown:
        raise ValueError(f"Unknown run {name} field(s): {', '.join(sorted(unknown))}")
    return {key: data.get(key) for key in fields}


@dataclass
class SuggestionRun:
    """One autolabel run over a dataset channel.

    Kept in ``labels/autolabel_runs.yaml``, outside the suggestion files, so the
    run an accepted label cites survives clearing the suggestions.

    Attributes:
        run_id: Unique id within the dataset
        started: tz-aware ISO time the run started
        finished: tz-aware ISO time the run ended (None while it runs)
        app_version: App version that ran it
        by: Labeller name or ``user@host``
        origin: Where it was launched (``provenance.ORIGIN_GUI`` / ``ORIGIN_CLI``)
        channel: Channel it labelled ("visible" | "lwir")
        model: Detector (``key``, ``id``, ``revision``, ``runtime``)
        config: Label schema (``file``, ``schema_version``, ``sha256``)
        thresholds: Detection thresholds used (``default``, and ``classes``: class id ->
            minimum)
        scope: Which images it covered (one of RUN_SCOPES)
        images: Images processed
        errors: Images that failed
        cancelled: True when the run was cancelled before the end
        attributes: Attribute model that suggested attribute values (``key``, ``id``,
            ``revision``, ``runtime``, as *model*); None when the run suggested none (no
            attribute model, or the schema suggests no attribute on its channel)
    """
    run_id: str
    started: str
    finished: Optional[str]
    app_version: str
    by: str
    origin: str
    channel: str
    model: Dict[str, Optional[str]]
    config: Dict[str, Optional[str]]
    thresholds: Dict[str, Any]
    scope: str
    images: int = 0
    errors: int = 0
    cancelled: bool = False
    attributes: Optional[Dict[str, Optional[str]]] = None

    def __post_init__(self) -> None:
        """Keep model, config, thresholds and attributes to their fixed fields (unknown keys
        raise ValueError)."""
        self.model = _structured("model", self.model, _RUN_MODEL_FIELDS)
        self.config = _structured("config", self.config, _RUN_CONFIG_FIELDS)
        self.thresholds = _structured("thresholds", self.thresholds, _RUN_THRESHOLD_FIELDS)
        if self.attributes is not None:
            self.attributes = _structured("attributes", self.attributes, _RUN_MODEL_FIELDS)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to YAML-compatible dict (``attributes`` only when the run has them)."""
        data = {
            "run_id": self.run_id,
            "started": self.started,
            "finished": self.finished,
            "app_version": self.app_version,
            "by": self.by,
            "origin": self.origin,
            "channel": self.channel,
            "model": dict(self.model),
            "config": dict(self.config),
            "thresholds": dict(self.thresholds),
            "scope": self.scope,
            "images": self.images,
            "errors": self.errors,
            "cancelled": self.cancelled,
        }
        if self.attributes is not None:
            data["attributes"] = dict(self.attributes)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SuggestionRun":
        """Create from YAML dict."""
        return cls(
            run_id=str(data["run_id"]),
            started=data["started"],
            finished=data.get("finished"),
            app_version=data["app_version"],
            by=data["by"],
            origin=data["origin"],
            channel=data["channel"],
            model=dict(data["model"]),
            config=dict(data["config"]),
            thresholds=dict(data.get("thresholds") or {}),
            scope=data["scope"],
            images=int(data.get("images", 0)),
            errors=int(data.get("errors", 0)),
            cancelled=bool(data.get("cancelled", False)),
            attributes=dict(data["attributes"]) if data.get("attributes") else None,
        )
