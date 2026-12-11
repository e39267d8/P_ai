"""Smoke tests for initial repository setup."""

import gradsim_ai
from gradsim_ai import apps, contracts, gate, llm_gateway, obs, pipeline


def test_package_imports() -> None:
    """All top-level subpackages should be importable."""
    assert gradsim_ai.__version__ == "0.1.0"
    assert contracts is not None
    assert llm_gateway is not None
    assert gate is not None
    assert obs is not None
    assert pipeline is not None
    assert apps is not None
