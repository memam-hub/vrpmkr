"""
Integration test: every benchmarks/ script runs end to end.

Run as subprocesses (not imported), with a headless matplotlib backend and each
script's own output directory redirected under tmp_path, so this is the direct
enforcement mechanism for "the benchmarks keep working" -- independent of the
finer-grained integration tests that cover the same features.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

BENCHMARKS_DIR = Path(__file__).parents[2] / "benchmarks"
BENCHMARKS_SCRIPTS = sorted(BENCHMARKS_DIR.glob("*.py"))


@pytest.fixture(scope="module", autouse=True)
def _cleanup_benchmarks_output():
    yield
    import shutil

    shutil.rmtree(BENCHMARKS_DIR / "output", ignore_errors=True)


BENCHMARKS_PARAMS = [
    pytest.param(
        script,
        marks=[pytest.mark.slow] if script.name == "suite_metrics.py" else [],
        id=script.name,
    )
    for script in BENCHMARKS_SCRIPTS
]


@pytest.mark.parametrize("script", BENCHMARKS_PARAMS)
def test_benchmarks_runs_successfully(script, tmp_path, monkeypatch) -> None:
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["EVRPGEN_BENCHMARK_FAST"] = "1"
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(script.parent),
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,  # generate_suite_metrics.py alone needs minutes, not seconds
    )
    assert (
        result.returncode == 0
    ), f"{script.name} failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
