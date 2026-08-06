"""
Regression tests: generation-time budget per ScenarioSize tier.

Not a precise benchmark -- budgets are generous (see module docstring in
TESTING_PLAN.md Sec.4.3.4) -- just a tripwire against a change that makes
the constructive heuristic pathologically slow (e.g., reintroducing excessive
fleet-growth retries, or memory/time blowup).

DARP is used for the large-size checks since it's consistently fast across
seeds; some freight "any"-stop-policy scenarios (VRPPD) can occasionally need
multiple outer generation attempts at XXL to satisfy the per-agent load-
availability requirement from a generation-time aggregate-pool heuristic (see
_sample_freight_requests) -- this is a known heuristic-quality limitation, not
a performance bug, and is tracked separately rather than scrutinized here.
"""

import time

import pytest

from evrpgen import (
    InstanceMaker,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)

pytestmark = pytest.mark.regression

# generous wall-clock budgets (seconds), observed-local-time headroom.
BUDGET_S = {
    ScenarioSize.XS: 2.0,
    ScenarioSize.S: 3.0,
    ScenarioSize.M: 5.0,
    ScenarioSize.L: 15.0,
}


@pytest.mark.parametrize("size", list(BUDGET_S))
def test_generation_completes_within_budget(size) -> None:
    maker = InstanceMaker(seed=7)
    t0 = time.perf_counter()
    instance = maker.generate_one(
        size,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=ProblemContext.DARP,
        seed=7,
    )
    elapsed = time.perf_counter() - t0
    instance.solution.validate_solution_feasibility()
    assert elapsed <= BUDGET_S[size], (
        f"generation for size {size} took {elapsed:.2f}s, budget is "
        f"{BUDGET_S[size]:.2f}s"
    )


@pytest.mark.slow
@pytest.mark.parametrize("size", [ScenarioSize.XL, ScenarioSize.XXL])
def test_large_size_generation_completes_within_budget(size) -> None:
    """
    DARP specifically: fast and reliable at every size after the
    exponential-probe/binary-search fleet-growth-search fix (old: O(fleet
    size) linear rebuilds could exceed several minutes at XL/XXL).
    """
    maker = InstanceMaker(seed=7)
    t0 = time.perf_counter()
    instance = maker.generate_one(
        size,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=ProblemContext.DARP,
        seed=7,
    )
    elapsed = time.perf_counter() - t0
    instance.solution.validate_solution_feasibility()
    assert elapsed <= 30.0


@pytest.mark.slow
def test_large_size_memory_stays_bounded_across_retries() -> None:
    """
    Regression guard for the fixed trip_dist/trip_time/phi_0/phi_1 memory
    blowup: generating several XXL instances in a row (including contexts/seeds
    that need multiple outer generation attempts) must not show unbounded RSS
    growth. Uses a generous, coarse threshold -- this is a tripwire, not a
    precise memory profile.
    """
    import resource

    def rss_mb() -> float:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    before = rss_mb()
    for context in (ProblemContext.DARP, ProblemContext.VRPB):
        maker = InstanceMaker(seed=3)
        instance = maker.generate_one(
            ScenarioSize.XXL,
            ScenarioType.RANDOM,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            ScenarioStress.NORMAL,
            context=context,
            seed=3,
        )
        instance.solution.validate_solution_feasibility()
    after = rss_mb()
    # a bounded implementation stays in the hundreds of MB even at XXL; the
    # previous (fixed) bug pushed multi-GB growth for a single instance.
    assert after - before <= 1_500.0, (
        f"RSS grew by {after - before:.0f} MB generating two XXL instances "
        "-- possible regression of the trip-matrix memory fix"
    )
