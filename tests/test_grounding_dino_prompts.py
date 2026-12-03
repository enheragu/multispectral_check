"""Grounding DINO prompt building and box → phrase assignment (no model download)."""
import math
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.services.labels.detection.grounding_dino import GroundingDinoDetector
from backend.services.labels.label_types import ClassDefinition, LabelConfig


def _config(classes):
    return LabelConfig(
        schema_version="2.0.0", dataset_meta={}, universal_attrs={},
        classes={str(c["id"]): ClassDefinition.from_dict(c) for c in classes},
    )


def test_explicit_prompt_is_used_verbatim():
    cfg = _config([
        {"id": 1, "name": "person", "aliases": ["pedestrian", "people"], "prompt": ["person"],
         "attributes": {"role": {"type": "enum", "options": ["pedestrian", "rider"]}}},
        {"id": 2, "name": "car", "prompt": "car . van",
         "attributes": {"type": {"type": "enum", "options": ["small", "large", "van"]}}},
    ])
    prompts = GroundingDinoDetector.build_prompts_from_config(cfg)
    assert prompts == {1: "person", 2: "car . van"}


def test_empty_prompt_excludes_class_from_detection():
    cfg = _config([
        {"id": 1, "name": "person", "prompt": ["person"]},
        {"id": 14, "name": "vegetation", "aliases": ["tree"], "prompt": []},
    ])
    assert GroundingDinoDetector.build_prompts_from_config(cfg) == {1: "person"}


def test_without_prompt_keeps_derived_phrases():
    cfg = _config([{"id": 3, "name": "heavy_vehicle", "aliases": ["bus", "truck"]}])
    assert GroundingDinoDetector.build_prompts_from_config(cfg) == {3: "heavy vehicle . bus . truck"}


def test_phrase_spans():
    spans = GroundingDinoDetector._phrase_spans("lamp post . utility pole . car .")
    assert [s[0] for s in spans] == ["lamp post", "utility pole", "car"]
    prompt = "lamp post . utility pole . car ."
    assert all(prompt[s:e] == p for p, s, e in spans)


def test_assign_queries_picks_single_phrase():
    # Tokens: [CLS] lamp post . utility pole . car . [SEP]
    owners = [-1, 0, 0, -1, 1, 1, -1, 2, -1, -1]
    prob = np.zeros((3, 256), dtype=np.float32)
    prob[0, [1, 2, 4]] = [0.40, 0.45, 0.42]   # lamp post wins over "utility"
    prob[1, 7] = 0.6                           # car
    prob[2, [3, 8]] = 0.9                      # only separators: ignored
    got = GroundingDinoDetector._assign_queries(prob, owners, threshold=0.3)
    assert [(q, k) for q, k, _ in got] == [(0, 0), (1, 2)]
    assert got[0][2] == np.float32(0.45)


def test_assign_queries_threshold():
    owners = [-1, 0, -1]
    prob = np.zeros((2, 256), dtype=np.float32)
    prob[0, 1] = 0.29
    prob[1, 1] = 0.31
    assert [q for q, _, _ in GroundingDinoDetector._assign_queries(prob, owners, 0.3)] == [1]


# ---------------------------------------------------------------------------
# Exact phrase lookup, duplicate phrases and detect() with a fake processor/model
# ---------------------------------------------------------------------------

_CLS, _SEP = 101, 102


def _tokenize(prompt):
    """Word-level stand-in for the BERT tokenizer: ids plus character offsets."""
    tokens = [(m.group(), m.start(), m.end()) for m in re.finditer(r"\w+|\.", prompt)]
    ids = [_CLS] + [1000 + sum(map(ord, t)) for t, _, _ in tokens] + [_SEP]
    offsets = [(0, 0)] + [(s, e) for _, s, e in tokens] + [(0, 0)]
    return ids, offsets


class _FakeTokenizer:
    def __call__(self, text, return_offsets_mapping=False, **_kw):
        ids, offsets = _tokenize(text)
        enc = {"input_ids": ids}
        if return_offsets_mapping:
            enc["offset_mapping"] = offsets
        return enc


class _FakeProcessor:
    """Records the processing kwargs; can feed ids that differ from its tokenizer."""

    def __init__(self, misaligned=False):
        self.tokenizer = _FakeTokenizer()
        self.misaligned = misaligned
        self.calls = []

    def __call__(self, images, text, return_tensors, **kwargs):
        self.calls.append(kwargs)
        ids, _ = _tokenize(text)
        if self.misaligned:
            ids = ids[:-1] + [7, _SEP]
        return {"input_ids": torch.tensor([ids]), "pixel_values": torch.zeros(1, 3, 2, 2)}


class _FakeModel:
    """One query per entry of ``hits``: (token index, probability) -> logits."""

    def __init__(self, hits):
        self.hits = hits

    def __call__(self, **inputs):
        logits = torch.full((1, len(self.hits), 256), -20.0)
        boxes = torch.zeros((1, len(self.hits), 4))
        for q, (tok, p) in enumerate(self.hits):
            logits[0, q, tok] = math.log(p / (1 - p))
            boxes[0, q] = torch.tensor([0.1 * (q + 1), 0.5, 0.1, 0.2])
        return SimpleNamespace(logits=logits, pred_boxes=boxes)


def _people_and_cars():
    return _config([
        {"id": 1, "name": "person", "prompt": ["man", "woman"]},
        {"id": 2, "name": "car", "prompt": ["car"]},
    ])


def _fake_loaded_detector(hits, misaligned=False):
    det = GroundingDinoDetector(confidence_threshold=0.30)
    det.configure_from_schema(_people_and_cars())
    det._processor = _FakeProcessor(misaligned)
    det._model = _FakeModel(hits)
    det._resolved_device = "cpu"
    return det


def test_phrase_lookup_is_exact():
    det = GroundingDinoDetector()
    det.configure_from_schema(_people_and_cars())
    assert det._match_label_to_class_id("man") == 1
    assert det._match_label_to_class_id("woman") == 1
    assert det._infer_attributes("man") == {"perceived_gender": "male", "age_group": "adult"}
    assert det._infer_attributes("woman") == {"perceived_gender": "female", "age_group": "adult"}
    # Partial or containing phrases no longer match
    for unknown in ("wo", "manhole", "sports car"):
        assert det._match_label_to_class_id(unknown) is None
        assert det._infer_attributes(unknown) == {}


def test_duplicate_phrase_raises():
    det = GroundingDinoDetector()
    det.set_class_prompts({1: "person"})
    with pytest.raises(ValueError, match="person"):
        det.set_class_prompts({1: "person . man", 2: "Person"})
    assert det.class_names == {1: "person"}  # previous prompts kept
    with pytest.raises(ValueError):
        GroundingDinoDetector().configure_from_schema(_config([
            {"id": 4, "name": "cycle", "prompt": ["bike"]},
            {"id": 7, "name": "loose_object", "prompt": ["bag", "bike"]},
        ]))


def test_detect_assigns_each_box_to_one_phrase():
    # Tokens of "man . woman . car .": [CLS] man . woman . car . [SEP]
    det = _fake_loaded_detector([(3, 0.6), (5, 0.4), (1, 0.1)])
    results = det.detect(np.zeros((20, 30, 3), np.uint8))

    assert [(r.class_id, r.phrase) for r in results] == [(1, "woman"), (2, "car")]
    assert results[0].attributes == {"perceived_gender": "female", "age_group": "adult"}
    assert results[0].confidence == pytest.approx(0.6)
    assert results[1].attributes == {}
    assert det._processor.calls == [{}]  # small image: processor default size


def test_detect_passes_explicit_zero_threshold():
    det = _fake_loaded_detector([(3, 0.6), (5, 0.4), (1, 0.1)])
    results = det.detect(np.zeros((20, 30, 3), np.uint8), 0.0)
    assert [r.phrase for r in results] == ["woman", "car", "man"]


def test_detect_processes_large_images_at_native_size():
    det = _fake_loaded_detector([(1, 0.6)])
    det.detect(np.zeros((100, 2000, 3), np.uint8))
    assert det._processor.calls == [{"size": {"shortest_edge": 1200, "longest_edge": 2000}}]


def test_unaligned_tokenisation_raises():
    det = _fake_loaded_detector([(1, 0.6)], misaligned=True)
    with pytest.raises(RuntimeError, match="tokenisation does not match"):
        det.detect(np.zeros((20, 30, 3), np.uint8))
