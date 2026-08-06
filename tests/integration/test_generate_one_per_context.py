"""Integration tests: one generate_one + validate pass per ProblemContext."""

import pytest

from evrpgen import (
    PROBLEM_CONTEXT_CONFIG,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("context", list(ProblemContext))
def test_generate_one_succeeds_and_validates(maker, context) -> None:
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=context,
    )
    instance.solution.validate_solution_feasibility()  # must not raise

    cfg = PROBLEM_CONTEXT_CONFIG[context]
    assert all(isinstance(a, cfg.agent_cls) for a in instance.scenario.agents.values())
    assert all(
        isinstance(r, cfg.request_cls) for r in instance.scenario.requests.values()
    )


@pytest.mark.parametrize(
    "context,checker",
    [
        (ProblemContext.VRPB, lambda r: r.is_pickup_only),
        (ProblemContext.VRPL, lambda r: r.is_delivery_only),
        (ProblemContext.VRPMDP, lambda r: r.is_mixed),
    ],
)
def test_freight_contexts_respect_stop_policy(maker, context, checker) -> None:
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=context,
    )
    assert all(checker(r) for r in instance.scenario.requests.values())


@pytest.mark.parametrize(
    "context,expected_start_load",
    [(ProblemContext.VRPB, 0.0), (ProblemContext.VRPL, None)],
)
def test_agents_start_load_matches_context_policy(
    maker, context, expected_start_load
) -> None:
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=context,
    )
    for a_name, journey in instance.solution.agent_journeys.items():
        agent = instance.scenario.agents[a_name]
        start_load = journey.node(0).load_dep
        if expected_start_load is not None:
            assert start_load == expected_start_load
        else:  # VRPL: agents start full, at their own capacity
            assert start_load == agent.load_model.max_load
