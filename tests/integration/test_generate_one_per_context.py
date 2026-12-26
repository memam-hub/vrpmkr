"""Integration tests: one instance for each context."""

import pytest
from conftest import generate

from vrpmkr import PROBLEM_CONTEXT_CONFIG, ProblemContext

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
