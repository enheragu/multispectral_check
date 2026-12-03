"""Grounding DINO zero-shot detector via HuggingFace Transformers.

Open-vocabulary object detection using text prompts.  Runs locally
on GPU (or CPU) – no cloud API required.

Requires:
    pip install transformers torch

Supported models (HuggingFace hub):
    - IDEA-Research/grounding-dino-base   (larger, higher accuracy)
    - IDEA-Research/grounding-dino-tiny   (smaller, faster)

Usage:
    detector = GroundingDinoDetector()
    detector.set_class_prompts({1: "person", 2: "car", 3: "bus . truck"})
    detector.load()
    results = detector.detect(image)
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.log_utils import log_debug, log_error, log_info, log_warning

from ..bbox_transform import bbox_iou
from .base import (
    DetectionModel,
    DetectionResult,
    ModelInfo,
)

# ---------------------------------------------------------------------------
# Lazy-import helpers (avoid heavy torch/transformers import at startup)
# ---------------------------------------------------------------------------

_lazy_cache: Dict[str, Any] = {}


def _get_transformers():
    """Lazy import of transformers classes."""
    if "AutoProcessor" not in _lazy_cache:
        try:
            from transformers import (
                AutoModelForZeroShotObjectDetection,
                AutoProcessor,
            )
            _lazy_cache["AutoProcessor"] = AutoProcessor
            _lazy_cache["AutoModel"] = AutoModelForZeroShotObjectDetection
        except ImportError as exc:
            raise ImportError(
                "transformers not installed. Install with: "
                "pip install transformers torch"
            ) from exc
    return _lazy_cache["AutoProcessor"], _lazy_cache["AutoModel"]


def _get_torch():
    """Lazy import of torch."""
    if "torch" not in _lazy_cache:
        try:
            import torch
            _lazy_cache["torch"] = torch
        except ImportError as exc:
            raise ImportError(
                "torch not installed. Install with: pip install torch"
            ) from exc
    return _lazy_cache["torch"]


def _get_pil_image():
    """Lazy import of PIL.Image."""
    if "PILImage" not in _lazy_cache:
        try:
            from PIL import Image as PILImage
            _lazy_cache["PILImage"] = PILImage
        except ImportError as exc:
            raise ImportError(
                "Pillow not installed. Install with: pip install Pillow"
            ) from exc
    return _lazy_cache["PILImage"]


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class GroundingDinoDetector(DetectionModel):
    """Grounding DINO zero-shot object detection model.

    Uses text prompts constructed from label schema class names to detect
    objects in a fully open-vocabulary manner.  Runs on local GPU/CPU via
    HuggingFace Transformers.

    Workflow
    --------
    1. Instantiate with model ID and thresholds.
    2. Call ``set_class_prompts()`` to define which classes to detect and the
       text phrases that describe them.
    3. Call ``load()`` (or let the first ``detect()`` auto-load).
    4. Call ``detect(image)`` to get ``DetectionResult`` objects whose
       ``class_id`` values are **schema** class IDs (not COCO IDs).

    Because the text prompts are derived from the label schema, the returned
    ``DetectionResult.class_id`` is already the schema class ID.  Use an
    identity ``ClassMapper`` (``ClassMapper.identity``) so that ``detection_to_suggestion`` passes
    the IDs through unchanged.

    Attributes
    ----------
    model_id : str
        HuggingFace model identifier.
    key : str | None
        Factory key reported in ``ModelInfo.key`` (``"gdino-base"``).
    confidence_threshold : float
        Minimum box confidence score (``box_threshold`` in GDINO parlance).
    device : str | None
        ``"cuda"``, ``"cpu"`` or ``None`` (auto-detect).

    Images whose longest edge exceeds the processor default
    (``_PROCESSOR_LONGEST_EDGE``) are processed at their native size, so
    small objects are not lost to downscaling.
    """

    # Known HuggingFace model IDs ↔ short display names
    KNOWN_MODELS: Dict[str, str] = {
        "IDEA-Research/grounding-dino-tiny": "gdino-tiny",
        "IDEA-Research/grounding-dino-base": "gdino-base",
    }

    # Processor default resize (shortest, longest edge) in pixels.
    _PROCESSOR_SHORTEST_EDGE: int = 800
    _PROCESSOR_LONGEST_EDGE: int = 1333

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-base",
        confidence_threshold: float = 0.30,
        device: Optional[str] = None,
        *,
        key: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.key = key
        self.confidence_threshold = confidence_threshold
        self.device = device

        # class_id (schema) → prompt text  (set via set_class_prompts)
        self._class_prompts: Dict[int, str] = {}
        # Reverse: lowered prompt text → schema class_id
        self._prompt_to_class_id: Dict[str, int] = {}
        # Reverse: lowered prompt text → inferred attribute values.
        # Example: "sedan" → {"type": "sedan"}  (we know the YAML attr).
        self._prompt_to_attrs: Dict[str, Dict[str, str]] = {}

        # Model state (populated by load())
        self._model: Any = None
        self._processor: Any = None
        self._model_info: Optional[ModelInfo] = None
        self._resolved_device: Optional[str] = None

    # ------------------------------------------------------------------
    # Class prompt management
    # ------------------------------------------------------------------

    def set_class_prompts(self, prompts: Dict[int, str]) -> None:
        """Define which classes to detect and the text that describes them.

        Args:
            prompts: ``{schema_class_id: text_phrase}``.
                Example::

                    {1: "person", 2: "car", 3: "bus . truck"}

                Each *value* is passed verbatim to Grounding DINO as part of
                the full text prompt.  Values **must not** contain a trailing
                period – the detector joins them with ``" . "``.

        Raises:
            ValueError: A phrase appears more than once (in one class or
                across classes), so a box could not be assigned to one class.
        """
        self._prompt_to_class_id = self.build_prompt_index(prompts)
        self._class_prompts = dict(prompts)
        log_debug(
            f"GDINO prompts set: {len(prompts)} classes – "
            f"{self._full_prompt_text()!r}",
            "DETECTION",
        )

    def configure_from_schema(self, config: Any) -> None:
        """One-call setup: build prompts + attribute inference table.

        Call this instead of ``build_prompts_from_config`` +
        ``set_class_prompts`` separately.  In addition to prompts it
        builds ``_prompt_to_attrs`` which maps each sub-phrase to the
        schema attribute it originated from, enabling automatic
        attribute inference at detection time.

        Example:  GDINO returns ``"sedan"`` → we know class=car **and**
        ``type=sedan`` because "sedan" came from ``car.attributes.type``.
        """
        prompts = self.build_prompts_from_config(config)
        self.set_class_prompts(prompts)
        self._build_attr_inference_table(config)

    def _build_attr_inference_table(self, config: Any) -> None:
        """Populate ``_prompt_to_attrs`` from the label schema.

        For each sub-type attribute option that made it into the prompt,
        record which attribute name it belongs to.  This lets us
        auto-fill attribute values on detected objects.
        """
        self._prompt_to_attrs = {}

        for class_def in config.classes.values():
            for attr_name, attr in (class_def.attributes or {}).items():
                if attr_name not in self._SUBTYPE_ATTRS:
                    continue
                if not (hasattr(attr, "options") and attr.options):
                    continue
                for opt in attr.options:
                    if not isinstance(opt, str):
                        continue
                    key = opt.replace("_", " ").strip().lower()
                    # Only record if this sub-phrase is actually in our
                    # prompt index AND belongs to the same class (it may
                    # have been registered under a different class due to
                    # aliases).
                    if key in self._prompt_to_class_id and \
                       self._prompt_to_class_id[key] == class_def.id:
                        self._prompt_to_attrs[key] = {attr_name: opt}

            # Aliases that also double as attribute values (e.g. "bus"
            # is both an alias of heavy_vehicle AND class=bus).
            for alias in (class_def.aliases or []):
                key = alias.replace("_", " ").strip().lower()
                if key not in self._prompt_to_attrs:
                    # Check if the alias matches any sub-type option
                    for attr_name, attr in (class_def.attributes or {}).items():
                        if attr_name not in self._SUBTYPE_ATTRS:
                            continue
                        if not (hasattr(attr, "options") and attr.options):
                            continue
                        opts_lower = {
                            str(o).replace("_", " ").lower(): o
                            for o in attr.options
                            if isinstance(o, str)
                        }
                        if key in opts_lower:
                            self._prompt_to_attrs[key] = {
                                attr_name: opts_lower[key]
                            }
                            break

        # Register visual synonyms that aren't YAML options but carry
        # inferred attributes (e.g. "woman" → perceived_gender=female).
        for class_id, synonyms in self._VISUAL_SYNONYMS.items():
            for term, attrs in synonyms:
                key = term.strip().lower()
                if key in self._prompt_to_class_id and \
                   self._prompt_to_class_id[key] == class_id:
                    if key not in self._prompt_to_attrs:
                        self._prompt_to_attrs[key] = dict(attrs)

        log_debug(
            f"Attribute inference table: {len(self._prompt_to_attrs)} entries",
            "DETECTION",
        )

    def _infer_attributes(self, phrase: str) -> Dict[str, str]:
        """Schema attribute values implied by a prompt phrase.

        Returns a dict of ``{attr_name: attr_value}`` that can be merged
        into the ``DetectionResult.attributes``, or an empty dict when the
        phrase carries no attribute.
        """
        return dict(self._prompt_to_attrs.get(phrase.strip().lower(), {}))

    @staticmethod
    def build_prompt_index(
        prompts: Dict[int, str], class_names: Optional[Dict[int, str]] = None,
    ) -> Dict[str, int]:
        """Build the reverse phrase→class_id lookup of *prompts*.

        *class_names* (``{class_id: name}``) only makes the error name the classes.

        Raises:
            ValueError: A phrase appears more than once (in one class or across
                classes), so a box could not be assigned to one class.
        """
        names = class_names or {}

        def _label(class_id: int) -> str:
            name = names.get(class_id)
            return f"{class_id} ({name})" if name else str(class_id)

        index: Dict[str, int] = {}
        for class_id, text in prompts.items():
            # A prompt may contain sub-phrases separated by " . " when a
            # single schema class maps to several GDINO categories (e.g.
            # heavy_vehicle → "bus . truck").  We index each sub-phrase.
            for part in text.split("."):
                key = part.strip().lower()
                if not key:
                    continue
                if key in index:
                    owner = index[key]
                    where = (f"twice in class {_label(class_id)}" if owner == class_id
                             else f"by classes {_label(owner)} and {_label(class_id)}")
                    raise ValueError(
                        f"Prompt phrase {key!r} is used {where}; "
                        "each phrase must belong to one class"
                    )
                index[key] = class_id
        return index

    def _full_prompt_text(self) -> str:
        """Build the full text prompt sent to GDINO.

        All sub-phrases from every class are joined with ``" . "``
        and terminated with a trailing ``" ."``.
        """
        parts: List[str] = []
        for text in self._class_prompts.values():
            for sub in text.split("."):
                sub = sub.strip()
                if sub:
                    parts.append(sub)
        if not parts:
            return ""
        return " . ".join(parts) + " ."

    # Maximum tokens the GDINO text encoder accepts.  The original model
    # was trained with a BERT tokeniser capped at 256 sub-word tokens
    # (including [CLS] and [SEP]).  We leave a small margin.
    _MAX_PROMPT_TOKENS: int = 245

    def _build_prompt_chunks(self) -> List[str]:
        """Split per-class prompts into chunks that fit the token limit.

        Each chunk is a self-contained ``" . "``-joined prompt string.
        The loaded tokeniser counts the actual sub-word tokens.
        """
        all_subs: List[str] = []
        for text in self._class_prompts.values():
            for sub in text.split("."):
                sub = sub.strip()
                if sub:
                    all_subs.append(sub)

        if not all_subs:
            return []

        # Build the single full prompt; if it fits, return as-is.
        full = " . ".join(all_subs) + " ."
        if self._estimate_tokens(full) <= self._MAX_PROMPT_TOKENS:
            return [full]

        # Greedy bin-packing into chunks
        chunks: List[str] = []
        current_subs: List[str] = []
        for sub in all_subs:
            candidate = " . ".join(current_subs + [sub]) + " ."
            if current_subs and self._estimate_tokens(candidate) > self._MAX_PROMPT_TOKENS:
                # Flush current chunk
                chunks.append(" . ".join(current_subs) + " .")
                current_subs = [sub]
            else:
                current_subs.append(sub)
        if current_subs:
            chunks.append(" . ".join(current_subs) + " .")

        log_debug(
            f"GDINO prompt split into {len(chunks)} chunks "
            f"(~{[self._estimate_tokens(c) for c in chunks]} tokens each)",
            "DETECTION",
        )
        return chunks

    def _estimate_tokens(self, text: str) -> int:
        """Return the number of tokens *text* produces (model must be loaded)."""
        enc = self._processor.tokenizer(
            text, add_special_tokens=True, truncation=False, verbose=False,
        )
        return len(enc["input_ids"])

    # ------------------------------------------------------------------
    # Model lifecycle
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Download (if needed) and load the model into GPU/CPU memory."""
        if self._model is not None:
            return  # Already loaded

        torch = _get_torch()
        AutoProcessor, AutoModel = _get_transformers()

        # Resolve device
        if self.device:
            device = self.device
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._resolved_device = device

        log_info(
            f"Loading Grounding DINO: {self.model_id} on {device}", "DETECTION"
        )

        self._processor = AutoProcessor.from_pretrained(self.model_id, use_fast=False)
        self._model = AutoModel.from_pretrained(self.model_id).to(device)

        import transformers

        short_name = self.KNOWN_MODELS.get(self.model_id, self.model_id)
        self._model_info = ModelInfo(
            name=short_name,
            version=transformers.__version__,
            source="huggingface-transformers",
            confidence_threshold=self.confidence_threshold,
            extra={"device": device},
            key=self.key,
            model_id=self.model_id,
            revision=self._model.config._commit_hash,
            runtime=f"transformers {transformers.__version__}",
        )
        log_info(f"Grounding DINO loaded: {short_name} on {device}", "DETECTION")

    def unload(self) -> None:
        """Release model from memory."""
        if self._model is not None:
            del self._model
            del self._processor
            self._model = None
            self._processor = None
            self._model_info = None
            self._resolved_device = None

            torch = _get_torch()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            log_debug("Grounding DINO model unloaded", "DETECTION")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------

    def detect(
        self,
        image: np.ndarray,
        confidence_threshold: Optional[float] = None,
    ) -> List[DetectionResult]:
        """Run open-vocabulary detection on a single image.

        Args:
            image: ``(H, W, C)`` numpy array in **BGR** format (OpenCV
                   convention used throughout the app).
            confidence_threshold: Override ``self.confidence_threshold``.

        Returns:
            List of ``DetectionResult`` whose ``class_id`` is the *schema*
            class ID (not a COCO ID).
        """
        if not self._class_prompts:
            log_warning(
                "GDINO detect() called with no class prompts – returning []",
                "DETECTION",
            )
            return []

        # Auto-load if needed
        if not self.is_loaded:
            self.load()

        torch = _get_torch()
        PILImage = _get_pil_image()

        box_thr = (
            self.confidence_threshold if confidence_threshold is None
            else confidence_threshold
        )
        chunks = self._build_prompt_chunks()

        if not chunks:
            return []

        # Convert BGR numpy → RGB PIL (required by the processor)
        image_rgb = image[:, :, ::-1] if image.ndim == 3 and image.shape[2] >= 3 else image
        pil_image = PILImage.fromarray(np.ascontiguousarray(image_rgb))

        detections: List[DetectionResult] = []

        # Images larger than the processor default are processed at their
        # native size (shortest_edge scaled proportionally) instead of being
        # downscaled, which keeps small objects detectable.
        proc_kwargs: Dict[str, Any] = {}
        longest = max(image.shape[:2])
        if longest > self._PROCESSOR_LONGEST_EDGE:
            ratio = longest / self._PROCESSOR_LONGEST_EDGE
            proc_kwargs["size"] = {
                "shortest_edge": int(self._PROCESSOR_SHORTEST_EDGE * ratio),
                "longest_edge": longest,
            }

        for chunk_prompt in chunks:
            # Tokenise + encode
            inputs = self._processor(
                images=pil_image, text=chunk_prompt, return_tensors="pt",
                **proc_kwargs,
            )
            inputs = {k: v.to(self._resolved_device) for k, v in inputs.items()}
            spans = self._phrase_spans(chunk_prompt)
            owners = self._token_phrase_owners(
                chunk_prompt, spans, inputs["input_ids"][0].tolist(),
            )

            # Inference
            with torch.no_grad():
                outputs = self._model(**inputs)

            pred_boxes = outputs.pred_boxes[0].cpu()
            for q, k, score in self._assign_queries(
                outputs.logits[0].sigmoid().cpu(), owners, box_thr,
            ):
                phrase = spans[k][0]
                class_id = self._match_label_to_class_id(phrase)
                if class_id is None:
                    log_debug(
                        f"GDINO phrase {phrase!r} has no schema mapping – skipped",
                        "DETECTION",
                    )
                    continue
                cx, cy, bw, bh = (float(v) for v in pred_boxes[q])
                detections.append(DetectionResult(
                    class_id=class_id,
                    class_name=self._class_prompts[class_id],
                    bbox=(cx, cy, bw, bh),
                    confidence=score,
                    attributes=self._infer_attributes(phrase),
                    phrase=phrase,
                ))

        # ── Cross-chunk NMS ──
        # When prompts are split across chunks the same physical object
        # may be detected in multiple chunks (e.g. "person" in chunk 1
        # and "man" in chunk 2, both mapping to class_id=1).  We suppress
        # same-class duplicates keeping the higher-confidence box.
        if len(chunks) > 1:
            before = len(detections)
            detections = self._cross_chunk_nms(detections)
            suppressed = before - len(detections)
            if suppressed:
                log_debug(
                    f"GDINO cross-chunk NMS removed {suppressed} duplicate(s), "
                    f"{len(detections)} remain",
                    "DETECTION",
                )

        log_debug(
            f"GDINO detected {len(detections)} objects "
            f"across {len(chunks)} prompt chunk(s)",
            "DETECTION",
        )
        return detections

    # ------------------------------------------------------------------
    # Box → phrase assignment
    # ------------------------------------------------------------------

    @staticmethod
    def _phrase_spans(prompt: str) -> List[Tuple[str, int, int]]:
        """Return ``(phrase, start, end)`` character spans of each sub-phrase."""
        spans: List[Tuple[str, int, int]] = []
        pos = 0
        for part in prompt.split("."):
            phrase = part.strip()
            if not phrase:
                continue
            start = prompt.index(phrase, pos)
            spans.append((phrase, start, start + len(phrase)))
            pos = start + len(phrase)
        return spans

    def _token_phrase_owners(
        self,
        prompt: str,
        spans: List[Tuple[str, int, int]],
        input_ids: List[int],
    ) -> List[int]:
        """Map each prompt token to the index of the sub-phrase it belongs to.

        Separators and special tokens map to ``-1``.

        Raises:
            RuntimeError: The tokeniser's ids differ from the ``input_ids``
                the processor fed to the model, so boxes cannot be assigned
                to phrases.
        """
        enc = self._processor.tokenizer(prompt, return_offsets_mapping=True)
        if list(enc["input_ids"]) != list(input_ids):
            log_error(
                f"GDINO tokenisation does not match the prompt {prompt!r}",
                "DETECTION",
            )
            raise RuntimeError("GDINO tokenisation does not match the prompt")
        owners: List[int] = []
        for start, end in enc["offset_mapping"]:
            owner = -1
            if end > start:
                for k, (_, s, e) in enumerate(spans):
                    if start >= s and end <= e:
                        owner = k
                        break
            owners.append(owner)
        return owners

    @staticmethod
    def _assign_queries(
        prob: Any, owners: List[int], threshold: float,
    ) -> List[Tuple[int, int, float]]:
        """Pick one sub-phrase per query from token probabilities.

        Args:
            prob: ``(num_queries, max_text_len)`` sigmoid scores (torch or numpy).
            owners: Sub-phrase index of each prompt token (``-1`` = none).
            threshold: Minimum box score.

        Returns:
            ``(query_index, phrase_index, score)`` for every query whose best
            phrase token reaches *threshold*.  The box score is that token's
            probability, so a box belongs to exactly one phrase instead of a
            merged label such as ``"tree palm tree"``.
        """
        p = np.asarray(prob, dtype=np.float32)[:, : len(owners)]
        own = np.asarray(owners)
        if not (own >= 0).any():
            return []
        p = np.where(own[None, :] >= 0, p, 0.0)
        best_tok = p.argmax(axis=1)
        best = p[np.arange(p.shape[0]), best_tok]
        return [
            (int(q), int(own[best_tok[q]]), float(best[q]))
            for q in np.nonzero(best >= threshold)[0]
        ]

    # ------------------------------------------------------------------
    # Cross-chunk NMS
    # ------------------------------------------------------------------

    @staticmethod
    def _cross_chunk_nms(
        detections: List[DetectionResult],
        iou_threshold: float = 0.70,
    ) -> List[DetectionResult]:
        """Suppress same-class duplicates from multi-chunk inference.

        When the prompt is split into chunks, the same physical object
        can appear in multiple chunks with the same (or very similar)
        bounding box.  This greedy NMS keeps the highest-confidence
        detection and discards lower-scored duplicates **only when they
        share the same class_id** and overlap above *iou_threshold*.

        A high IoU threshold (0.70) is used intentionally: two *distinct*
        instances of the same class standing close together rarely exceed
        0.70 IoU, while a true duplicate from a different prompt chunk
        will have IoU > 0.90.
        """
        if not detections:
            return detections

        # Sort by confidence descending — keep the best first
        ranked = sorted(detections, key=lambda d: d.confidence, reverse=True)
        keep: List[DetectionResult] = []
        suppressed = [False] * len(ranked)

        for i, det_i in enumerate(ranked):
            if suppressed[i]:
                continue
            keep.append(det_i)
            for j in range(i + 1, len(ranked)):
                if suppressed[j]:
                    continue
                det_j = ranked[j]
                # Only suppress same-class boxes
                if det_j.class_id != det_i.class_id:
                    continue
                if bbox_iou(det_i.bbox, det_j.bbox) >= iou_threshold:
                    suppressed[j] = True

        return keep

    # ------------------------------------------------------------------
    # Label → class-ID matching
    # ------------------------------------------------------------------

    def _match_label_to_class_id(self, label: str) -> Optional[int]:
        """Schema class ID of a prompt phrase (exact match), or None."""
        return self._prompt_to_class_id.get(label.strip().lower())

    # ------------------------------------------------------------------
    # ABC required properties / helpers
    # ------------------------------------------------------------------

    def get_model_info(self) -> ModelInfo:
        if self._model_info is not None:
            return self._model_info
        short_name = self.KNOWN_MODELS.get(self.model_id, self.model_id)
        return ModelInfo(
            name=short_name,
            version="unknown",
            source="huggingface-transformers",
            confidence_threshold=self.confidence_threshold,
            key=self.key,
            model_id=self.model_id,
        )

    @property
    def supported_class_ids(self) -> List[int]:
        """Return the schema class IDs that have prompts configured."""
        return list(self._class_prompts.keys())

    @property
    def class_names(self) -> Dict[int, str]:
        """Return schema class ID → prompt text."""
        return dict(self._class_prompts)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    # Attribute names whose enum options describe *visual sub-types* that
    # Grounding DINO can recognise.  Everything else (state, material,
    # condition, location, activity, gender…) is post-detection metadata
    # and would only waste precious token budget.
    _SUBTYPE_ATTRS: frozenset[str] = frozenset(
        {"type", "class", "propulsion", "service", "category",
         "role", "age_group"}
    )

    # Max enum options to include per sub-type attribute.  Generous limit
    # so that classes with many visual sub-types (street_furniture has 9)
    # get full coverage in the prompt.
    _MAX_SUBTYPE_OPTIONS: int = 15

    # When a class has at least this many specific terms (aliases +
    # sub-type options + visual synonyms), the generic class name is
    # dropped from the prompt.  This forces GDINO to return a specific
    # sub-type label (e.g. "bench" instead of "street furniture") so
    # that _infer_attributes() can resolve the attribute automatically.
    _MIN_SPECIFIC_TO_DROP_GENERIC: int = 3

    # Extra visual synonyms that help detection but don't appear in the
    # YAML schema.  These are appended to the class prompt and their
    # inferred attributes are registered for reverse mapping.
    # Format: {schema_class_id: [(term, {attr: val}), ...]}
    _VISUAL_SYNONYMS: Dict[int, List[Tuple[str, Dict[str, str]]]] = {
        1: [  # person
            ("man",   {"perceived_gender": "male",   "age_group": "adult"}),
            ("woman", {"perceived_gender": "female", "age_group": "adult"}),
            ("boy",   {"perceived_gender": "male",   "age_group": "child"}),
            ("girl",  {"perceived_gender": "female", "age_group": "child"}),
        ],
    }

    @staticmethod
    def build_prompts_from_config(config: Any) -> Dict[int, str]:
        """Build a ``{class_id: prompt_text}`` dict from a ``LabelConfig``.

        The prompt is optimised for Grounding DINO's 256-token text limit
        and for **attribute inference**: we want the model to return a
        *specific* sub-type term (``bench``, ``trash bag``) rather than
        an abstract class name (``street furniture``, ``loose object``).

        Strategy:

        * **Explicit prompt** → a class with ``prompt`` in the schema uses
          exactly those phrases (``prompt: []`` leaves it out); the rules
          below only apply to classes without it.
        * **Aliases** → each becomes a sub-phrase (``bus . truck``).
        * **Sub-type attribute options** → from attributes that name
          *what the object is* (``type``, ``class``, ``propulsion``,
          ``service``, ``category``), e.g. ``sedan . suv . van``.
        * **Visual synonyms** → extra detection terms (``man``, ``woman``).
        * **Generic class name** → included ONLY when there aren't
          enough specific terms (< ``_MIN_SPECIFIC_TO_DROP_GENERIC``).
          Dropping it forces GDINO to return specific sub-types, which
          map cleanly to schema attributes via ``_infer_attributes()``.
        * Options that duplicate another class's name/alias are skipped
          to avoid cross-class detection confusion.

        Sub-phrases are deduplicated and joined with ``" . "``.
        """
        # Build a global set of all class names + aliases (lowercased)
        # so that sub-type options don't collide across classes.
        _global_names: dict[str, int] = {}  # lowered term → owning class_id
        for class_def in config.classes.values():
            _global_names[class_def.name.replace("_", " ").lower()] = class_def.id
            for alias in (class_def.aliases or []):
                _global_names[alias.replace("_", " ").lower()] = class_def.id

        # Terms that are never useful for open-vocabulary detection
        _skip = {"unknown", "none", "other"}

        prompts: Dict[int, str] = {}
        for class_def in config.classes.values():
            # An explicit schema prompt is used verbatim; [] = manual-only class.
            explicit = getattr(class_def, "prompt", None)
            if explicit is not None:
                if explicit:
                    prompts[class_def.id] = " . ".join(explicit)
                continue

            parts: List[str] = []

            # 1. Primary name (human-readable)
            parts.append(class_def.name.replace("_", " "))

            # 2. Aliases ("bus", "truck", …)
            for alias in (class_def.aliases or []):
                parts.append(alias.replace("_", " "))

            # 3. Only *sub-type* attribute options, with collision guard
            for attr_name, attr in (class_def.attributes or {}).items():
                if attr_name not in GroundingDinoDetector._SUBTYPE_ATTRS:
                    continue
                if not (hasattr(attr, "options") and attr.options):
                    continue
                added = 0
                for opt in attr.options:
                    if added >= GroundingDinoDetector._MAX_SUBTYPE_OPTIONS:
                        break
                    if not isinstance(opt, str):
                        continue
                    clean = opt.replace("_", " ")
                    low = clean.lower()
                    if low in _skip:
                        continue
                    # Skip if this term is the name/alias of a *different* class
                    owner = _global_names.get(low)
                    if owner is not None and owner != class_def.id:
                        continue
                    parts.append(clean)
                    added += 1

            # Append visual synonyms for this class (detection-boosting
            # terms not in the YAML, e.g. "man", "woman" for person).
            for term, _attrs in GroundingDinoDetector._VISUAL_SYNONYMS.get(
                class_def.id, [],
            ):
                low = term.lower()
                owner = _global_names.get(low)
                if owner is not None and owner != class_def.id:
                    continue  # owned by another class – skip
                parts.append(term)

            # Deduplicate while preserving order, lowercase comparison
            seen: set[str] = set()
            unique: List[str] = []
            for p in parts:
                key = p.strip().lower()
                if key and key not in seen:
                    seen.add(key)
                    unique.append(p.strip())

            # Drop the generic class name when enough specific terms
            # exist.  This forces GDINO to return "bench" instead of
            # "street furniture", enabling attribute inference.
            generic = class_def.name.replace("_", " ").strip()
            specific = [u for u in unique if u.lower() != generic.lower()]
            if len(specific) >= GroundingDinoDetector._MIN_SPECIFIC_TO_DROP_GENERIC:
                unique = specific

            prompts[class_def.id] = " . ".join(unique)
        return prompts
