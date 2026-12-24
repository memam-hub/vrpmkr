"""
Regression tests: a broader (context, size, seed) sufficiency sweep.

Guards against the class of bug where a new constraint (like max_shift_h)
or a change to request/agent defaults quietly makes some size/context
combination infeasible for most seeds -- which has happended before.
Marked slow: intended for nightly CI, not every push (see TESTING_PLAN.md
Sec.4.3.5/Sec.6).

Known limitation that may surface: VRPPD's unconstrained "any" stop policy
(see InstanceMaker._sample_freight_requests) uses a generation-time aggregate
load-pool heuristic that doesn't guarantee *per-agent* feasibility, so some
seeds at XXL can need many outer generation attempts (occasionally more than
the bound below) before succeeding. This is a known heuristic-quality
limitation, not a bug this test is meant to catch -- an occasional VRPPD/XXL
failure here is expected until that's addressed properly; however, a failure
for any *other* context/size is not expected/accepted.
"""

import pytest

from vrpmkr import (
    InstanceGenerationError,
    InstanceMaker,
    ProblemContext,
    ScenarioArrival,
    ScenarioLimits,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)

pytestmark = [pytest.mark.regression, pytest.mark.slow]

FAST_SIZES = [ScenarioSize.XS, ScenarioSize.S, ScenarioSize.M, ScenarioSize.L]
SEEDS = [1, 2, 3]
HARD_WINDOWS = ScenarioLimits(max_delay_min=0.0)
LARGE_SIZE_MAX_ATTEMPTS = 60  # bounded explicitly; see module docstring


@pytest.mark.parametrize("limits", [None, HARD_WINDOWS], ids=["default", "hard"])
@pytest.mark.parametrize("context", list(ProblemContext))
@pytest.mark.parametrize("size", FAST_SIZES)
def test_generation_succeeds_for_every_size_context_combo(
    context, size, limits
) -> None:
    for seed in SEEDS:
        maker = InstanceMaker(seed=seed)
        try:
            instance = maker.generate_one(
                size,
                ScenarioType.RANDOM,
                ScenarioArrival.INCREASING,
                ScenarioTiming.LOOSE,
                ScenarioStress.NORMAL,
                context=context,
                seed=seed,
                limits=limits,
            )
        except InstanceGenerationError as exc:
            pytest.fail(
                f"generation failed for context={context}, size={size}, "
                f"seed={seed}: {exc}"
            )
        instance.solution.validate_solution_feasibility()


@pytest.mark.parametrize("context", list(ProblemContext))
def test_generation_succeeds_for_xl_xxl(context) -> None:
    for size in (ScenarioSize.XL, ScenarioSize.XXL):
        maker = InstanceMaker(seed=1)
        try:
            instance = maker.generate_one(
                size,
                ScenarioType.RANDOM,
                ScenarioArrival.INCREASING,
                ScenarioTiming.LOOSE,
                ScenarioStress.NORMAL,
                context=context,
                seed=1,
                max_attempts=LARGE_SIZE_MAX_ATTEMPTS,
            )
        except InstanceGenerationError as exc:
            pytest.fail(f"generation failed for context={context}, size={size}: {exc}")
        instance.solution.validate_solution_feasibility()
