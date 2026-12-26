"""
Regression tests: generous limits on the time and memory for generating instances. They
only find large problems, such as trying every fleet size one after the other.
"""

import time

import pytest
from conftest import generate

from vrpmkr import InstanceMaker, ProblemContext, ScenarioSize

pytestmark = pytest.mark.regression

# Rides, since freight instances of the largest size sometimes need several attempts
SECONDS = {
    ScenarioSize.XS: 2.0,
    ScenarioSize.S: 3.0,
    ScenarioSize.M: 5.0,
    ScenarioSize.L: 15.0,
    ScenarioSize.XL: 30.0,
    ScenarioSize.XXL: 30.0,
}
SLOW = (ScenarioSize.XL, ScenarioSize.XXL)


@pytest.mark.parametrize(
    "size",
    [pytest.param(s, marks=pytest.mark.slow) if s in SLOW else s for s in SECONDS],
)
def test_generation_completes_within_budget(size) -> None:
    start = time.perf_counter()
    instance = generate(InstanceMaker(seed=7), size, ProblemContext.DARP)
    elapsed = time.perf_counter() - start
    instance.solution.validate_solution_feasibility()
    assert elapsed <= SECONDS[size]


@pytest.mark.slow
def test_memory_stays_bounded_for_the_largest_size() -> None:
    """Tables for all pairs of nodes must not take several GB."""
    import resource  # not on Windows

    def peak_mb() -> float:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    before = peak_mb()
    for context in (ProblemContext.DARP, ProblemContext.VRPB):
        generate(InstanceMaker(seed=3), ScenarioSize.XXL, context)
    assert peak_mb() - before <= 1_500.0
