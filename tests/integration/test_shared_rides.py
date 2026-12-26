"""Integration tests: routes with several rides on board at the same time."""

import json

import pytest
from conftest import ORIGIN, make_scenario

from vrpmkr import (
    BaseJourney,
    ChargingStation,
    DrivingCycle,
    PassengerAgent,
    PassengerRequest,
    ProblemContext,
    ProblemInstance,
    ProblemScenario,
    ProblemSolution,
    ScenarioLimits,
    SolutionFeasibilityError,
)

pytestmark = pytest.mark.integration

STATION = "f_1_1"


def _ride(first_km: float, last_km: float, passengers: int = 1) -> PassengerRequest:
    """A ride along the x-axis at any time of the day, so its windows overlap."""
    return PassengerRequest(
        pickup_location=(first_km * 1000.0, 0.0),
        delivery_location=(last_km * 1000.0, 0.0),
        pickup_node_idx=0,
        delivery_node_idx=0,
        load_psg=passengers,
        tw_pickup_early=0.0,
        tw_pickup_late=400.0,
        tw_delivery_early=0.0,
        tw_delivery_late=400.0,
    )


def _scenario(*rides: PassengerRequest) -> ProblemScenario:
    """One agent that drives 1 km per minute, and a station at 5 km."""
    return make_scenario(
        ProblemContext.DARP,
        [PassengerAgent(**ORIGIN)],
        rides,
        [ChargingStation(location=(5000.0, 0.0), node_idx=0)],
        driving_cycle=DrivingCycle.constant(60.0),
    )


@pytest.mark.parametrize(
    ("visits", "loads"),
    [
        (["p_1", "p_2", "d_1", "d_2"], [2, 3, 1, 0]),
        (["p_1", "p_2", "d_2", "d_1"], [2, 3, 2, 0]),
    ],
)
def test_overlapping_rides_are_feasible_and_survive_saving(visits, loads) -> None:
    scenario = _scenario(_ride(1.0, 8.0, passengers=2), _ride(2.0, 9.0))
    solution = ProblemSolution.from_routes(scenario, {"agent_1": visits})
    solution.validate_solution_feasibility()
    journey = solution.agent_journeys["agent_1"]
    assert [n.load_dep for n in journey.nodes[1:-1]] == loads

    instance = ProblemInstance(scenario=scenario, solution_in=solution)
    loaded = ProblemInstance.from_dict(json.loads(json.dumps(instance.to_dict())))
    loaded.solution.validate_solution_feasibility()
    assert loaded.solution.agent_journeys["agent_1"].route == journey.route


def test_request_can_be_inserted_into_another_ride() -> None:
    scenario = _scenario(_ride(1.0, 8.0), _ride(2.0, 7.0))
    journey = BaseJourney.from_route(scenario, "agent_1", ["p_1", "d_1"])
    assert journey.insert_request("request_2", 2, delivery_idx=2)
    assert journey.route[1:-1] == ["p_1", "p_2", "d_2", "d_1"]


@pytest.mark.parametrize(
    "second",
    [
        pytest.param(_ride(2.0, 7.0, passengers=5), id="capacity"),
        pytest.param(_ride(2.0, 20.0), id="ride time of the first passenger"),
    ],
)
def test_infeasible_shared_ride_leaves_the_route_unchanged(second) -> None:
    scenario = _scenario(_ride(1.0, 8.0, passengers=2), second)
    journey = BaseJourney.from_route(scenario, "agent_1", ["p_1", "d_1"])
    assert not journey.insert_request("request_2", 2, delivery_idx=2)
    assert journey.route[1:-1] == ["p_1", "d_1"]


@pytest.mark.parametrize("is_allowed", [False, True])
def test_station_with_passengers_on_board(is_allowed) -> None:
    scenario = _scenario(_ride(1.0, 8.0), _ride(9.0, 10.0))
    scenario.limits = ScenarioLimits(allows_charging_with_passengers=True)
    # charge so little that the ride does not take too long
    visits = ["p_1", STATION, "d_1", "p_2", "d_2"]
    solution = ProblemSolution(
        scenario=scenario,
        agent_journeys={
            "agent_1": BaseJourney.from_route(
                scenario, "agent_1", visits, soc_targets={STATION: 0.0}
            )
        },
    )
    scenario.limits = ScenarioLimits(allows_charging_with_passengers=is_allowed)
    journey = BaseJourney.from_route(
        scenario, "agent_1", visits, soc_targets={STATION: 0.0}
    )
    assert journey.is_feasible == is_allowed
    if is_allowed:
        solution.validate_solution_feasibility()
    else:
        with pytest.raises(SolutionFeasibilityError, match="with passengers on board"):
            solution.validate_solution_feasibility()
