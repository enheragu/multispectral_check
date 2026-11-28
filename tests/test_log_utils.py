"""Tests for logging helpers."""
import re

from common.log_utils import get_timestamp


def test_get_timestamp_is_well_formed():
    # Regression: the closing ']' used to be eaten by a [:-3] slice on a format that
    # already contained ']', so every log line printed e.g. '[15:23:28.0231' with no
    # closing bracket and 4 fractional digits.
    ts = get_timestamp()
    assert re.fullmatch(r"\[\d{2}:\d{2}:\d{2}\.\d{3}\]", ts), ts
