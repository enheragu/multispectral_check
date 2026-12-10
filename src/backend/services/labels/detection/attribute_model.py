"""Attribute model: suggests enum attribute values of boxes that already exist (zero-shot).

It never creates, moves or removes a box: it compares the crop of each box with one text
phrase per option of an attribute (the schema's ``suggest`` block, AttributeSuggestion)
and gives the most likely option with its probability. LabelService decides what is kept
(min_probability, min_height, only empty attributes) and records it.

The model is SigLIP 2 (HuggingFace transformers), loaded lazily on CUDA when available,
else on the CPU (the GUI and the CLIs warn first, common.compute_device). Crops, phrase
templates and scoring are the ones measured in the December 2026 audit of DatasetUMH
(6,537 persons with manual attributes): the box with a 10 % margin on each side, the
mean text embedding of a few templates per channel, and a softmax over the options.

Usage:
    model = create_attribute_model("siglip2-so400m")
    guesses = model.classify(image_bgr, "visible", [(bbox, {"role": rule})])
    guesses[0]["role"]  # AttributeGuess(value="pedestrian", probability=0.98)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from common.log_utils import log_debug, log_info, log_warning

if TYPE_CHECKING:
    from backend.services.labels.bbox_transform import BBox
    from backend.services.labels.label_types import AttributeSuggestion


@dataclass(frozen=True)
class AttributeModelSpec:
    """A loadable attribute model.

    Attributes:
        key: Identifier recorded by runs and labels (``"siglip2-so400m"``).
        display_name: Name shown in the GUI.
        model_id: HuggingFace id.
        download: Size of the first download, for the GUI.
    """
    key: str
    display_name: str
    model_id: str
    download: str


ATTRIBUTE_MODELS: Tuple[AttributeModelSpec, ...] = (
    AttributeModelSpec(
        key="siglip2-so400m",
        display_name="SigLIP 2 (so400m, 384 px)",
        model_id="google/siglip2-so400m-patch14-384",
        download="~4.3 GB",
    ),
)
# The attribute model the GUI and the CLI use unless told otherwise.
DEFAULT_ATTRIBUTE_MODEL = ATTRIBUTE_MODELS[0].key

# Phrase templates per channel; the text embedding of an option is their mean.
_TEMPLATES: Dict[str, Tuple[str, ...]] = {
    "visible": ("a photo of {}.", "a cropped photo of {}.", "a low resolution photo of {}."),
    "lwir": ("a thermal image of {}.", "an infrared photo of {}.", "a black and white photo of {}."),
}
# Context added around a box on each side, as a fraction of its width and height.
_CROP_MARGIN = 0.10
# Smallest crop classified, in pixels (width, height): below it there is nothing to see.
_MIN_CROP = (4, 8)
# Crops per forward pass.
_BATCH = 32
# SigLIP text inputs are padded to this length, as the model was trained.
_TEXT_LENGTH = 64


@dataclass(frozen=True)
class AttributeGuess:
    """The most likely option of an attribute for one box, and its probability."""
    value: str
    probability: float


def attribute_model_spec(key: str) -> AttributeModelSpec:
    """The spec of the attribute model *key*.

    Raises:
        ValueError: no attribute model has the key.
    """
    spec = next((s for s in ATTRIBUTE_MODELS if s.key == key), None)
    if spec is None:
        raise ValueError(f"Unknown attribute model {key!r} "
                         f"(expected one of {', '.join(s.key for s in ATTRIBUTE_MODELS)})")
    return spec


def create_attribute_model(key: str) -> "AttributeModel":
    """The attribute model *key*, not loaded yet (raises ValueError for an unknown key)."""
    return AttributeModel(attribute_model_spec(key))


class AttributeModel:
    """A zero-shot image-text model that classifies box crops into attribute options.

    Not thread-safe: one caller at a time, like the detectors.
    """

    def __init__(self, spec: AttributeModelSpec) -> None:
        self.spec = spec
        self._model: Any = None
        self._processor: Any = None
        self._device: Optional[str] = None
        self._revision: Optional[str] = None
        self._runtime: Optional[str] = None
        # (channel, phrases) -> (options, normalised text embeddings [options, dim])
        self._text_cache: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], Tuple[List[str], Any]] = {}

    @property
    def key(self) -> str:
        """The registry key (recorded by runs and labels)."""
        return self.spec.key

    @property
    def is_loaded(self) -> bool:
        """The weights are in memory."""
        return self._model is not None

    def record(self) -> Dict[str, Optional[str]]:
        """The model as a run and a label record it: ``key``, ``id``, and, once loaded,
        ``revision`` (HF commit hash) and ``runtime``."""
        return {"key": self.spec.key, "id": self.spec.model_id,
                "revision": self._revision, "runtime": self._runtime}

    def load(self) -> None:
        """Download (the first time) and load the weights: CUDA when available, else the CPU."""
        if self._model is not None:
            return
        import torch
        import transformers
        from transformers import AutoModel, AutoProcessor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            log_warning(f"Attribute model {self.spec.key} runs on the CPU (much slower)", "DETECTION")
        log_info(f"Loading attribute model {self.spec.model_id} on {device}", "DETECTION")
        dtype = torch.float16 if device == "cuda" else torch.float32
        self._processor = AutoProcessor.from_pretrained(self.spec.model_id)
        self._model = AutoModel.from_pretrained(self.spec.model_id, dtype=dtype).to(device).eval()
        self._device = device
        self._revision = self._model.config._commit_hash
        self._runtime = f"transformers {transformers.__version__}"
        log_info(f"Attribute model loaded: {self.spec.display_name} on {device}", "DETECTION")

    def unload(self) -> None:
        """Release the weights (the GPU memory too)."""
        if self._model is None:
            return
        import torch

        self._model = self._processor = None
        self._device = None
        self._text_cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log_debug(f"Attribute model {self.spec.key} unloaded", "DETECTION")

    def classify(
        self,
        image: np.ndarray,
        channel: str,
        queries: Sequence[Tuple["BBox", Mapping[str, "AttributeSuggestion"]]],
    ) -> List[Dict[str, AttributeGuess]]:
        """The most likely option of each queried attribute, per box.

        Args:
            image: The whole image, BGR (H, W, 3), as the dataset sources read it.
            channel: Channel of the image ("visible" | "lwir"): picks the phrase templates.
            queries: Per box, its bbox (normalised x_center, y_center, width, height) and
                the attributes to classify with their ``suggest`` rules (phrases).

        Returns:
            Per query, attribute -> AttributeGuess; empty for a crop too small to classify.
            No threshold is applied here.
        """
        import torch
        from PIL import Image

        self.load()
        results: List[Dict[str, AttributeGuess]] = [{} for _ in queries]
        crops: List[Tuple[int, Any]] = []
        for index, (bbox, _) in enumerate(queries):
            crop = _crop(image, bbox)
            if crop is not None:
                crops.append((index, Image.fromarray(np.ascontiguousarray(crop[:, :, ::-1]))))
        scale = self._model.logit_scale.exp().float().detach()
        for start in range(0, len(crops), _BATCH):
            batch = crops[start:start + _BATCH]
            embeddings = self._image_embeddings([pil for _, pil in batch])
            for (index, _), embedding in zip(batch, embeddings):
                for name, rule in queries[index][1].items():
                    options, text = self._text_embeddings(channel, rule.phrases)
                    probabilities = torch.softmax(scale * embedding @ text.T, dim=-1)
                    best = int(probabilities.argmax())
                    results[index][name] = AttributeGuess(options[best], round(float(probabilities[best]), 4))
        return results

    def _image_embeddings(self, images: List[Any]) -> Any:
        """Normalised image embeddings [n, dim] (float32) of PIL images."""
        import torch

        with torch.no_grad():
            inputs = self._processor(images=images, return_tensors="pt").to(self._device)
            if self._device == "cuda":
                inputs = {k: (v.half() if v.dtype == torch.float32 else v) for k, v in inputs.items()}
            features = _tensor(self._model.get_image_features(**inputs))
        return torch.nn.functional.normalize(features.float(), dim=-1)

    def _text_embeddings(self, channel: str, phrases: Mapping[str, str]) -> Tuple[List[str], Any]:
        """Options and their normalised text embeddings for *channel* (cached): each option's
        embedding is the mean of its phrase in every template of the channel."""
        import torch

        cache_key = (channel, tuple(phrases.items()))
        cached = self._text_cache.get(cache_key)
        if cached is not None:
            return cached
        templates = _TEMPLATES[channel]
        rows = []
        with torch.no_grad():
            for phrase in phrases.values():
                inputs = self._processor(text=[t.format(phrase) for t in templates], padding="max_length",
                                         max_length=_TEXT_LENGTH, return_tensors="pt").to(self._device)
                features = _tensor(self._model.get_text_features(**inputs))
                rows.append(torch.nn.functional.normalize(features.float(), dim=-1).mean(0))
        embeddings = torch.nn.functional.normalize(torch.stack(rows), dim=-1)
        self._text_cache[cache_key] = (list(phrases), embeddings)
        return self._text_cache[cache_key]


def _tensor(output: Any) -> Any:
    """The embedding tensor of a get_*_features call (transformers 5 returns a model
    output whose pooler_output holds it)."""
    return output if hasattr(output, "dim") else output.pooler_output


def _crop(image: np.ndarray, bbox: "BBox") -> Optional[np.ndarray]:
    """The box with _CROP_MARGIN of context on each side, clipped to the image; None when
    smaller than _MIN_CROP."""
    height, width = image.shape[:2]
    cx, cy, w, h = bbox
    half_w, half_h = w * (0.5 + _CROP_MARGIN), h * (0.5 + _CROP_MARGIN)
    x0, x1 = int(max(0.0, (cx - half_w) * width)), int(min(float(width), (cx + half_w) * width))
    y0, y1 = int(max(0.0, (cy - half_h) * height)), int(min(float(height), (cy + half_h) * height))
    if x1 - x0 < _MIN_CROP[0] or y1 - y0 < _MIN_CROP[1]:
        return None
    return image[y0:y1, x0:x1]
