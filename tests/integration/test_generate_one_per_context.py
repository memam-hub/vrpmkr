"""Integration tests: one instance for each context."""

import pytest
from conftest import generate, town_map

from vrpmkr import PROBLEM_CONTEXT_CONFIG, ProblemContext, ScenarioSize

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("context", list(ProblemContext))
def test_generate_one_succeeds_and_validates(maker, context) -> None:
    instance = generate(maker, context=context)
    instance.solution.validate_solution_feasibility()
    config = PROBLEM_CONTEXT_CONFIG[context]
    scenario = instance.scenario
    assert {type(a) for a in scenario.agents.values()} == {config.agent_cls}
    assert {type(r) for r in scenario.requests.values()} == {config.request_cls}
    for name, journey in instance.solution.agent_journeys.items():
        start = journey.node(0).load_dep
        if config.start_load == "empty":
            assert start == 0.0
        elif config.start_load == "full":
            assert start == scenario.agents[name].max_load


@pytest.mark.parametrize("streets", [None, "small_town"])
def test_every_map_starts_at_zero(maker, streets) -> None:
    town = None if streets is None else town_map(streets)
    scenario = generate(maker, size=ScenarioSize.L, streets=town).scenario
    side_m = 10_000.0 if town is None else town.area[2]
    for x, y in (node.location for node in scenario.network.nodes):
        assert 0.0 <= x <= side_m
        assert 0.0 <= y <= side_m
    assert town is None or town.area[:2] == (0.0, 0.0)
