"""Integration tests: scenarios without stations, and problems without energy."""

import itertools
import math

import pytest
from conftest import ORIGIN, generate

from vrpmkr import (
    PROBLEM_CONTEXT_CONFIG,
    BaseAgent,
    DrivingCycle,
    EnergyConsumptionModel,
    InstanceMaker,
    ProblemContext,
    ProblemInstance,
    ScenarioSize,
)

pytestmark = pytest.mark.integration

COUNTS = {"max_agents": 4, "requests": 6, "stations": 0, "duplicates": 0}


@pytest.mark.parametrize("context", list(ProblemContext))
def test_zero_station_generation_succeeds_and_validates(
    maker, context, tmp_path
) -> None:
    instance = generate(maker, ScenarioSize.CUSTOM, context, custom_counts=COUNTS)
    loaded = ProblemInstance.from_json(instance.to_json(tmp_path / "instance.json"))
    for found in (instance, loaded):
        assert found.scenario.stations == {}
        found.solution.validate_solution_feasibility()
    for name, plot in (
        ("network.png", instance.scenario.plot_network),
        ("routes.png", instance.solution.plot_routes),
    ):
        plot(show=False, outfile=str(tmp_path / name))
        assert (tmp_path / name).stat().st_size > 0


def _without_energy(context: ProblemContext) -> BaseAgent:
    agent_cls = PROBLEM_CONTEXT_CONFIG[context].agent_cls
    return agent_cls(**ORIGIN, discharge_model_in=EnergyConsumptionModel.none())


@pytest.mark.parametrize("context", list(ProblemContext))
def test_basic_problems_have_no_energy_streets_or_windows(context) -> None:
    maker = InstanceMaker(seed=4)
    maker.freight_window_share = 0.0
    instance = generate(
        maker,
        ScenarioSize.M,
        context,
        agent_pool=[(_without_energy(context), "depot_1")],
        station_pool=[],
        driving_cycle=DrivingCycle.constant(10.0),
    )
    instance.solution.validate_solution_feasibility()
    scenario = instance.scenario
    assert scenario.stations == {}
    if context != ProblemContext.DARP:
        assert all(r.tw_early == 0.0 for r in scenario.requests.values())
    for name, journey in instance.solution.agent_journeys.items():
        for first, second in itertools.pairwise(journey.nodes):
            meters = math.dist(first.location, second.location)
            assert scenario.network.dist(first.name, second.name) == pytest.approx(
                meters
            )
            assert scenario.network.time(
                first.name, second.name, name
            ) == pytest.approx(meters / 600)
            assert second.soc_arr == first.soc_dep
    again = InstanceMaker.from_recipe(instance.recipe())
    assert again.scenario.stations == {}
