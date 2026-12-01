"""Shared test setup: keep the suite away from local credentials and the working directory.

The task tests import the Kaggle Benchmarks SDK, which reads the model proxy settings when
it is imported, and the SDK writes *.task.json and *.run.json files into the working
directory when a task is defined or run. So before any test module is imported, this
removes the proxy settings from the environment and moves into an empty temporary
directory. It moves back once the tests have run, before the coverage report is written.
"""

import os
import shutil
import tempfile
from pathlib import Path

import pytest

from agents._cli import MODEL_PROXY_SETTINGS

_START_DIR = Path.cwd()
_work_dir: Path | None = None


def pytest_configure(config):
    global _work_dir
    for name in MODEL_PROXY_SETTINGS:
        os.environ.pop(name, None)
    _work_dir = Path(tempfile.mkdtemp(prefix="fraud-defense-tests-"))
    os.chdir(_work_dir)


@pytest.fixture(scope="session", autouse=True)
def _return_to_the_start_dir_after_the_tests():
    yield
    os.chdir(_START_DIR)


def pytest_unconfigure(config):
    os.chdir(_START_DIR)
    if _work_dir is not None:
        shutil.rmtree(_work_dir, ignore_errors=True)
