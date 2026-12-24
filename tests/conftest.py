"""Shared fixtures."""

from __future__ import annotations

import pytest
from fakes import make_page


@pytest.fixture
def pages():
    """Three pages: a long one, a short one and another long one."""
    return [
        make_page(0, "alpha " * 60),
        make_page(1, "beta " * 10),
        make_page(2, "gamma " * 60),
    ]
