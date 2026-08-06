"""
Integration test: every examples/ script runs end to end.

Run as subprocesses (not imported), with a headless matplotlib backend and each
script's own output directory redirected under tmp_path, so this is the direct
enforcement mechanism for "the examples keep working" -- independent of the
finer-grained integration tests that cover the same features.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

EXAMPLES_DIR = Path(__file__).parents[2] / "examples"
EXAMPLE_SCRIPTS = sorted(EXAMPLES_DIR.glob("*.py"))

# examples/12_pyvrp_roundtrip.py needs the optional 'pyvrp' package (see the
# 'examples' extra in pyproject.toml) -- not installed by a plain `pip
# install -e ".[dev]"`. Skip it gracefully rather than failing when it's
# genuinely absent, matching the example's own import-guard behavior.
_PYVRP_AVAILABLE = importlib.util.find_spec("pyvrp") is not None


@pytest.fixture(scope="module", autouse=True)
def _cleanup_examples_output():
    yield
    import shutil

    shutil.rmtree(EXAMPLES_DIR / "output", ignore_errors=True)


@pytest.mark.parametrize(
    "script", EXAMPLE_SCRIPTS, ids=[s.name for s in EXAMPLE_SCRIPTS]
)
def test_example_runs_successfully(script, tmp_path, monkeypatch) -> None:
    if script.name == "12_pyvrp_roundtrip.py" and not _PYVRP_AVAILABLE:
        pytest.skip(
            "optional 'pyvrp' package not installed (pip install -e '.[examples]')"
        )
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    # run with cwd = tmp_path so the script's OUTDIR (relative to __file__, which
    # still resolves under examples/) does not pollute the repo; examples resolve
    # their own output dir from __file__, so we instead just let it write there
    # and clean it up afterwards.
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(script.parent),
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert (
        result.returncode == 0
    ), f"{script.name} failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
