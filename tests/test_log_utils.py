"""Tests for logging helpers."""
import re

import pytest

from common import log_utils
from common.log_utils import get_timestamp


def test_get_timestamp_is_well_formed():
    # Regression: the closing ']' used to be eaten by a [:-3] slice on a format that
    # already contained ']', so every log line printed e.g. '[15:23:28.0231' with no
    # closing bracket and 4 fractional digits.
    ts = get_timestamp()
    assert re.fullmatch(r"\[\d{2}:\d{2}:\d{2}\.\d{3}\]", ts), ts


def test_set_log_level_enables_debug(monkeypatch, capsys):
    monkeypatch.setattr(log_utils, "_LOG_LEVEL", log_utils._LOG_LEVEL)  # restored after the test
    log_utils.set_log_level("ERROR")
    log_utils.log_debug("hidden-debug")
    log_utils.set_log_level("debug")
    log_utils.log_debug("shown-debug")
    err = capsys.readouterr().err
    assert "hidden-debug" not in err
    assert "shown-debug" in err


def test_set_log_level_rejects_unknown_name():
    with pytest.raises(ValueError):
        log_utils.set_log_level("VERBOSE")
