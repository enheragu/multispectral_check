"""The metadata panel shows each value as written in the image YAML.

YAML 1.1 reads a zero-padded number as octal, so "imgName: 000730" used to be shown as 472.
"""
from pathlib import Path

from backend.dataset_loader import DatasetLoader


def test_zero_padded_values_are_shown_as_written(tmp_path: Path) -> None:
    for channel in ("lwir", "visible"):
        (tmp_path / channel).mkdir()
        (tmp_path / channel / "000730.png").write_bytes(b"")
        (tmp_path / channel / "000730.yaml").write_text(
            "imgName: 000730\nros.frameCounter: 730\ncamera.gain: -1\n", encoding="utf-8"
        )
    loader = DatasetLoader(str(tmp_path))
    loader.load_dataset()

    metadata = loader.get_metadata("000730", "lwir")

    assert metadata == {"imgName": "000730", "ros.frameCounter": "730", "camera.gain": "-1"}
