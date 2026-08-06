"""
Integration tests: scenarios with zero charging stations (agents must return
to depot after energy depletion), and the three-tier CS/hub heuristic fallback.
"""

import pytest

from evrpgen import (
    InstanceMaker,
    ProblemContext,
    ProblemInstance,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)

pytestmark = pytest.mark.integration

ZERO_STATION_COUNTS = {
    "max_agents": 4,
    "requests": 6,
    "stations": 0,
    "duplicates": 0,
}


@pytest.mark.parametrize("context", list(ProblemContext))
def test_zero_station_generation_succeeds_and_validates(maker, context) -> None:
    instance = maker.generate_one(
        ScenarioSize.CUSTOM,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=context,
        custom_counts=ZERO_STATION_COUNTS,
    )
    assert len(instance.scenario.stations) == 0
    instance.solution.validate_solution_feasibility()
    # no station could possibly have been visited
    for journey in instance.solution.agent_journeys.values():
        assert journey.visited_stations == []


def test_zero_station_scenarios_occur_naturally_for_xs(maker) -> None:
    zero_count = 0
    for seed in range(30):
        instance = InstanceMaker(seed=seed).generate_one(
            ScenarioSize.XS,
            ScenarioType.RANDOM,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            ScenarioStress.NORMAL,
            seed=seed,
        )
        if len(instance.scenario.stations) == 0:
            zero_count += 1
    assert zero_count > 0


def test_zero_station_network_round_trips_through_json(maker, tmp_path) -> None:
    instance = maker.generate_one(
        ScenarioSize.CUSTOM,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=ProblemContext.VRPB,
        custom_counts=ZERO_STATION_COUNTS,
    )
    path = tmp_path / "zero_station.json"
    instance.to_json(str(path))
    reloaded = ProblemInstance.from_json(str(path))
    reloaded.solution.validate_solution_feasibility()
    assert len(reloaded.scenario.stations) == 0


def test_plots_work_with_zero_stations(maker, tmp_path) -> None:
    instance = maker.generate_one(
        ScenarioSize.CUSTOM,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=ProblemContext.DARP,
        custom_counts=ZERO_STATION_COUNTS,
    )
    net_path = tmp_path / "network.png"
    routes_path = tmp_path / "routes.png"
    instance.scenario.plot_network(show=False, outfile=str(net_path))
    instance.solution.plot_routes(show=False, outfile=str(routes_path))
    assert net_path.exists() and net_path.stat().st_size > 0
    assert routes_path.exists() and routes_path.stat().st_size > 0


class TestCustomCountsStationValidation:
    def test_zero_stations_is_accepted(self, maker) -> None:
        counts = maker._validate_custom_counts(ScenarioSize.CUSTOM, ZERO_STATION_COUNTS)
        assert counts["stations"] == 0

    def test_positive_stations_still_enforces_cs_copy_sufficiency(self, maker) -> None:
        with pytest.raises(ValueError):
            maker._validate_custom_counts(
                ScenarioSize.CUSTOM,
                {"max_agents": 10, "requests": 5, "stations": 1, "duplicates": 0},
            )
