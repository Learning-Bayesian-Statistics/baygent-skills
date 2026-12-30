from pathlib import Path

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: statistical null/power checks (deselect with -m 'not slow')"
    )


@pytest.fixture
def workdir(tmp_path: Path) -> Path:
    return tmp_path
