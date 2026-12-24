"""
Unit tests for agent<->station compatibility (BaseAgent.compatible_station_kinds) in
the scenario check, the constructive heuristic, and the solution validator.

Layout, on one line: station_near ("slow") at 1 km, the depot at 0 km, and station_far
("fast") at -3 km, so that the incompatible station is always the nearest one.
"""

import pytest

from vrpmkr import (
    BaseJourney,
    ChargingStation,
    ConstructiveHeuristic,
    DepotNode,
    DrivingCycle,
    FinalSolutionNode,
    FreightAgent,
    FreightRequest,
    InitialSolutionNode,
    Network,
    NodeType,
    ProblemContext,
    ProblemScenario,
    ProblemSolution,
    ScenarioArrival,
    ScenarioFeasibilityError,
    ScenarioSize,
    ScenarioSpec,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
    SolutionFeasibilityError,
    StationSolutionNode,
)
from vrpmkr.solvers.constructive import _RouteBuilder

pytestmark = pytest.mark.unit


def _soc_per_km() -> float:
    """SoC that a default freight agent uses per km (nearly linear beyond 15 km)."""
    agent = FreightAgent(location=(0.0, 0.0), node_idx=0)
    segments = DrivingCycle.cadc_freight().segments_from_dist(20_000.0)
    return agent.energy_per_trip(segments, 0.0) / 20.0


def _scenario(
    kinds: list[str] | None,
    *,
    request_km: float = 2.0,
    near_km: float = 1.0,
    far_km: float = -3.0,
    soc_min: float = 0.0,
) -> ProblemScenario:
    """A one-agent, one-request VRPB scenario with a "slow" and a "fast" station."""
    agent = FreightAgent(
        location=(0.0, 0.0),
        node_idx=0,
        depot_name="depot_1",
        soc_min=soc_min,
        compatible_station_kinds=kinds,
    )
    agents = {"agent_1": agent}
    requests = {
        "request_1": FreightRequest(
            location=(request_km * 1000.0, 0.0),
            node_idx=0,
            load_pickup=1.0,
            tw_early=0.0,
            tw_late=300.0,
        )
    }
    stations = {
        "station_1": ChargingStation(
            location=(near_km * 1000.0, 0.0), node_idx=0, kind="slow"
        ),
        "station_2": ChargingStation(
            location=(far_km * 1000.0, 0.0), node_idx=0, kind="fast"
        ),
    }
    depots = {"depot_1": DepotNode(location=(0.0, 0.0), node_idx=0)}
    network = Network.from_data(
        agents, requests, stations, depots, driving_cycle=DrivingCycle.cadc_freight()
    )
    spec = ScenarioSpec(
        size=ScenarioSize.XS,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        stress=ScenarioStress.NORMAL,
        index=1,
        seed=1,
        context=ProblemContext.VRPB,
    )
    return ProblemScenario(
        spec=spec,
        agents=agents,
        requests=requests,
        stations=stations,
        depots=depots,
        nr_duplicates=0,
        network=network,
        generation_data=spec.to_dict(),
    )


@pytest.mark.parametrize(
    ("kinds", "expected"),
    [(None, True), ([], False), (["slow"], True), (["fast"], False)],
)
def test_can_use_station(kinds, expected) -> None:
    agent = FreightAgent(
        location=(0.0, 0.0), node_idx=0, compatible_station_kinds=kinds
    )
    station = ChargingStation(location=(0.0, 0.0), node_idx=0, kind="slow")
    assert agent.can_use_station(station) is expected


@pytest.mark.parametrize(
    ("kinds", "expected"),
    [(None, "station_1"), (["fast"], "station_2"), ([], None)],
)
def test_heuristic_picks_the_nearest_compatible_station(kinds, expected) -> None:
    scenario = _scenario(kinds)
    builder = _RouteBuilder(scenario)
    start = scenario.network.single_node("agent_1").name
    station = builder._nearest_reachable_station("agent_1", start, 1.0)
    creator = scenario.network.node(station).creator if station else None
    assert creator == expected


def test_heuristic_serves_requests_without_any_compatible_station() -> None:
    solution = ConstructiveHeuristic().solve(_scenario([]))
    solution.validate_solution_feasibility()
    assert solution.agent_journeys["agent_1"].visited_stations == []


def _visit(scenario: ProblemScenario, creator: str) -> ProblemSolution:
    """A route that serves the request, then charges at the given station."""
    network = scenario.network
    solution = ConstructiveHeuristic().solve(scenario)
    journey: BaseJourney = solution.agent_journeys["agent_1"]
    assert isinstance(journey.node(0), InitialSolutionNode)
    assert isinstance(journey.node(-1), FinalSolutionNode)
    node = network.single_node(creator)
    assert journey._insert_station(
        StationSolutionNode(
            name=node.name,
            type=NodeType.station,
            location=node.location,
            cs_name=creator,
        ),
        -1,
    )
    return solution


def test_validator_accepts_a_compatible_station() -> None:
    _visit(_scenario(["fast"]), "station_2").validate_solution_feasibility()


def test_validator_rejects_an_incompatible_station() -> None:
    solution = _visit(_scenario(["fast"]), "station_1")
    with pytest.raises(SolutionFeasibilityError, match="cannot use"):
        solution.validate_solution_feasibility()


def test_scenario_check_ignores_unreachable_incompatible_stations() -> None:
    # the range is 30 km: "fast" at -40 km is out of reach from the depot
    limits = {"far_km": -40.0, "soc_min": 1.0 - 30.0 * _soc_per_km()}
    with pytest.raises(ScenarioFeasibilityError, match="cannot reach"):
        _scenario(None, **limits)
    _scenario(["slow"], **limits)  # must not raise


def test_scenario_check_needs_a_compatible_station_near_the_request() -> None:
    # the range is 30 km, and the request is at 20 km: a round trip from the depot
    # (40 km) is too long, but one from the station at 19 km is not
    limits = {
        "request_km": 20.0,
        "near_km": 19.0,
        "soc_min": 1.0 - 30.0 * _soc_per_km(),
    }
    _scenario(["slow"], **limits)  # must not raise
    with pytest.raises(ScenarioFeasibilityError, match="unreachable"):
        _scenario(["fast"], **limits)
