"""The package imports and has a version."""

from __future__ import annotations

import sentiment_transformer


def test_package_has_a_version() -> None:
    assert sentiment_transformer.__version__ == "0.1.0"
