"""Integration tests: several depots and own fleets (agent_pool)."""

import pytest
from conftest import ORIGIN, generate

from vrpmkr import (
    FreightAgent,
    LoadCapacityModel,
    Network,
    PassengerAgent,
    ProblemContext,
)

pytestmark = pytest.mark.integration

VRPB = ProblemContext.VRPB


def _agent(max_load: float) -> FreightAgent:
    return FreightAgent(**ORIGIN, load_model_in=LoadCapacityModel(0.0, max_load))


@pytest.mark.parametrize("nr_depots", [1, 2, 4])
def test_agents_start_at_the_generated_depots(maker, nr_depots) -> None:
    scenario = generate(maker, context=VRPB, nr_depots=nr_depots).scenario
    assert len(scenario.depots) == nr_depots
    for agent in scenario.agents.values():
        assert agent.location == scenario.depots[agent.depot_name].location


@pytest.mark.parametrize(
    ("agent_class", "depot"), [(PassengerAgent, "depot_1"), (FreightAgent, "depot_99")]
)
def test_unsuitable_pool_is_rejected(maker, agent_class, depot) -> None:
    with pytest.raises(ValueError):
        generate(maker, context=VRPB, agent_pool=[(agent_class(**ORIGIN), depot)])


def test_fleet_that_cannot_carry_a_request_is_skipped_early(maker, monkeypatch) -> None:
    """
    A single van is too small for some requests. This is found before its network is
    built, and the fleet then grows until it works.
    """
    fleets = []  # sizes for which a network was built
    from_data = Network.from_data.__func__

    def counting(cls, *args, **kwargs):
        fleets.append(len(args[0]))
        return from_data(cls, *args, **kwargs)

    monkeypatch.setattr(Network, "from_data", classmethod(counting))
    pool = [(_agent(100.0), "depot_1"), (_agent(2_000.0), "depot_2")]
    instance = generate(maker, context=VRPB, nr_depots=2, agent_pool=pool, seed=5)
    instance.solution.validate_solution_feasibility()
    assert fleets and 1 not in fleets
    max_loads = {"depot_1": 100.0, "depot_2": 2_000.0}
    agents = instance.scenario.agents.values()
    assert {a.depot_name: a.max_load for a in agents} == max_loads
