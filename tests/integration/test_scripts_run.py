"""Integration tests: every example and every benchmark runs from start to end."""

import importlib.util
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).parents[2]
FOLDERS = (ROOT / "examples", ROOT / "benchmarks")
NEEDS_PYVRP = pytest.mark.skipif(
    importlib.util.find_spec("pyvrp") is None,
    reason="needs the optional package pyvrp: pip install -e '.[examples]'",
)
MARKS = {
    "12_pyvrp_roundtrip.py": NEEDS_PYVRP,
    "compare_with_pyvrp.py": NEEDS_PYVRP,
}


@pytest.fixture(scope="module", autouse=True)
def remove_output() -> Iterator[None]:
    yield
    for folder in FOLDERS:
        shutil.rmtree(folder / "output", ignore_errors=True)


@pytest.mark.parametrize(
    "script",
    [
        pytest.param(script, id=script.name, marks=MARKS.get(script.name, ()))
        for folder in FOLDERS
        for script in sorted(folder.glob("*.py"))
    ],
)
def test_script_runs(script) -> None:
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=script.parent,
        env=os.environ | {"MPLBACKEND": "Agg", "VRPMKR_BENCHMARK_FAST": "1"},
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
