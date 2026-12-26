"""Integration tests: scenarios without stations, where agents only return to depots."""

import pytest
from conftest import generate

from vrpmkr import InstanceMaker, ProblemContext, ProblemInstance, ScenarioSize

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


def test_some_small_scenarios_have_no_stations() -> None:
    assert any(
        not generate(InstanceMaker(seed), ScenarioSize.XS).scenario.stations
        for seed in range(30)
    )
