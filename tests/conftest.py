"""Shared pytest options."""

from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--models-dir",
        default=str(Path(__file__).resolve().parents[1] / "models"),
        help="Directory with local trained checkpoints.",
    )
    parser.addoption(
        "--require-checkpoints",
        action="store_true",
        help="Fail instead of skipping when a checkpoint is missing.",
    )


@pytest.fixture
def checkpoint(request):
    """Return a locator for local checkpoint files."""

    def locate(name):
        path = Path(request.config.getoption("--models-dir")) / name

        if path.is_file():
            return path

        message = f"Checkpoint not available: {path}"

        if request.config.getoption("--require-checkpoints"):
            pytest.fail(message)

        pytest.skip(message)

    return locate
