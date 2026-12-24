"""Integration tests: generation, suites, and JSON files with hard limits."""

import json

import pytest

from vrpmkr import (
    FreightAgent,
    InstanceMaker,
    ProblemContext,
    ProblemInstance,
    RequestSolutionNode,
    ScenarioArrival,
    ScenarioLimits,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)

pytestmark = pytest.mark.integration


def _generate(
    context: ProblemContext,
    limits: ScenarioLimits | None = None,
    size: ScenarioSize = ScenarioSize.L,
    **kwargs,
) -> ProblemInstance:
    instance = InstanceMaker(seed=1).generate_one(
        size,
        ScenarioType.RANDOM,
        ScenarioArrival.OVERLAPPING,
        ScenarioTiming.TIGHT,
        ScenarioStress.NORMAL,
        context=context,
        limits=limits,
        **kwargs,
    )
    instance.solution.validate_solution_feasibility()
    return instance


def _delays(instance: ProblemInstance) -> list[float]:
    return [
        node.t_dly
        for journey in instance.solution.agent_journeys.values()
        for node in journey.nodes
        if isinstance(node, RequestSolutionNode)
    ]


@pytest.mark.parametrize("context", list(ProblemContext))
def test_hard_time_windows_allow_no_delay(context) -> None:
    instance = _generate(context, ScenarioLimits(max_delay_min=0.0))
    assert max(_delays(instance)) <= 1.0e-6


def test_darp_delay_is_limited_by_default() -> None:
    assert max(_delays(_generate(ProblemContext.DARP))) <= 15.0 + 1.0e-6
    unlimited = _generate(ProblemContext.DARP, ScenarioLimits())
    assert max(_delays(unlimited)) > 15.0


def test_fleet_grows_until_the_cost_limit_holds() -> None:
    def fleet(max_cost: float | None) -> int:
        agent = FreightAgent(location=(0.0, 0.0), node_idx=0, max_cost=max_cost)
        instance = _generate(ProblemContext.VRPL, agent_pool=[(agent, "depot_1")])
        for a_name, journey in instance.solution.agent_journeys.items():
            cost = sum(instance.scenario.agent_costs(a_name, journey.nodes).values())
            assert max_cost is None or cost <= max_cost + 1.0e-6
        return len(instance.scenario.agents)

    assert fleet(90.0) > fleet(None)


def test_limits_survive_json_and_regeneration(tmp_path) -> None:
    limits = ScenarioLimits(max_delay_min=0.0, max_ride_factor=3.0)
    instance = _generate(ProblemContext.DARP, limits, ScenarioSize.S)
    path = instance.to_json(tmp_path / "instance.json")
    assert ProblemInstance.from_json(path).scenario.limits == limits
    again = InstanceMaker(seed=1).generate_from_json_seed(path)
    assert json.dumps(again.to_dict()) == json.dumps(instance.to_dict())


def test_suite_passes_the_limits_on(tmp_path) -> None:
    maker = InstanceMaker(seed=1)
    rows = maker.generate_suite(
        tmp_path,
        per_size=3,
        sizes=[ScenarioSize.S],
        context=ProblemContext.VRPB,
        limits=ScenarioLimits(max_delay_min=0.0),
    )
    for row in rows:
        loaded = ProblemInstance.from_json(row["instance_file"])
        assert loaded.scenario.limits.has_hard_time_windows
