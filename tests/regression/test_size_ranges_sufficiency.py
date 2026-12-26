"""
Regression tests: every size works in every context, with several seeds. They find new
rules or defaults that make some combinations infeasible.

VRPPD is the weak point: its load balance only holds for the whole fleet, not for each
agent, so the largest size can need many attempts.
"""

import pytest
from conftest import generate

from vrpmkr import (
    InstanceMaker,
    ProblemContext,
    ScenarioLimits,
    ScenarioSize,
)

pytestmark = [pytest.mark.regression, pytest.mark.slow]

FAST_SIZES = [ScenarioSize.XS, ScenarioSize.S, ScenarioSize.M, ScenarioSize.L]
SEEDS = [1, 2, 3]
HARD_WINDOWS = ScenarioLimits(max_delay_min=0.0)
LARGE_SIZE_MAX_ATTEMPTS = 60


@pytest.mark.parametrize("limits", [None, HARD_WINDOWS], ids=["default", "hard"])
@pytest.mark.parametrize("context", list(ProblemContext))
@pytest.mark.parametrize("size", FAST_SIZES)
def test_generation_succeeds_for_every_size_context_combo(
    context, size, limits
) -> None:
    for seed in SEEDS:
        instance = generate(InstanceMaker(seed=seed), size, context, limits=limits)
        instance.solution.validate_solution_feasibility()


@pytest.mark.parametrize("context", list(ProblemContext))
@pytest.mark.parametrize("size", [ScenarioSize.XL, ScenarioSize.XXL])
def test_generation_succeeds_for_xl_xxl(context, size) -> None:
    maker = InstanceMaker(seed=1)
    instance = generate(maker, size, context, max_attempts=LARGE_SIZE_MAX_ATTEMPTS)
    instance.solution.validate_solution_feasibility()
