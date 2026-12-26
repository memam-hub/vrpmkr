"""
Unit tests for validation.validate_solution against solutions that an external
algorithm could return: each test breaks one rule of a feasible solution.
"""

from collections.abc import Callable

import pytest

from vrpmkr import (
    BaseJourney,
    ConstructiveHeuristic,
    ProblemScenario,
    ProblemSolution,
    SolutionFeasibilityError,
    StationSolutionNode,
)

pytestmark = pytest.mark.unit


def _used_journey(solution: ProblemSolution) -> BaseJourney:
    return next(j for j in solution.agent_journeys.values() if not j.is_unused)


def _add_station(solution: ProblemSolution, a_name: str) -> None:
    station = next(iter(solution.scenario.stations))
    copy = solution.scenario.network.station_copies(station)[0]
    assert solution.agent_journeys[a_name].insert_station(copy.name, -1)


def _start_elsewhere(solution: ProblemSolution) -> None:
    journey = _used_journey(solution)
    journey.node(0).name = journey.node(-1).name


def _skip_depot(solution: ProblemSolution) -> None:
    _used_journey(solution)._nodes.pop()


def _start_with_free_energy(solution: ProblemSolution) -> None:
    for node in _used_journey(solution)._nodes:
        node.soc_arr += 0.5
        node.soc_dep += 0.5


def _skip_service(solution: ProblemSolution) -> None:
    journey = _used_journey(solution)
    shift = journey.node(-2).t_dep - journey.node(-2).t_arr
    journey.node(-2).t_dep -= shift
    journey.node(-1).t_arr -= shift
    journey.node(-1).t_dep -= shift


def _arrive_too_early(solution: ProblemSolution) -> None:
    _used_journey(solution).node(-1).t_arr -= 5.0


def _hide_delay(solution: ProblemSolution) -> None:
    journey = _used_journey(solution)
    node = journey.node(1)
    request = solution.scenario.requests[node.request_name]
    late = "tw_pickup_late" if hasattr(request, "tw_pickup_late") else "tw_late"
    early = late.replace("late", "early")
    setattr(request, early, 0.0)
    setattr(request, late, node.t_arr - 5.0)
    node.t_dly = 0.0


def _serve_another_request(solution: ProblemSolution) -> None:
    node = _used_journey(solution).node(1)
    others = [r for r in solution.scenario.requests if r != node.request_name]
    node.request_name = others[0]


def _drain_battery(solution: ProblemSolution) -> None:
    _used_journey(solution).node(1).soc_arr = -1.0


def _overload(solution: ProblemSolution) -> None:
    _used_journey(solution).node(-2).load_dep = 1.0e9


def _exceed_shift(solution: ProblemSolution) -> None:
    agent = solution.scenario.agents[_used_journey(solution)._agent_name]
    agent.max_shift_h = 0.01


def _add_unknown_agent(solution: ProblemSolution) -> None:
    solution.agent_journeys["agent_99"] = _used_journey(solution)


@pytest.mark.parametrize("kind", ["passenger", "freight"])
@pytest.mark.parametrize(
    ("break_rule", "message"),
    [
        (_start_elsewhere, "starts at"),
        (_skip_depot, "end at a depot"),
        (_start_with_free_energy, "own SoC"),
        (_skip_service, "before service ends"),
        (_arrive_too_early, "arrival time mismatch"),
        (_hide_delay, "too little delay"),
        (_serve_another_request, "does not belong"),
        (_drain_battery, "SoC below minimum"),
        (_overload, "exceeds capacity"),
        (_exceed_shift, "max_shift_h"),
        (_add_unknown_agent, "unknown agent"),
    ],
)
def test_broken_rule_is_rejected(
    break_rule: Callable[[ProblemSolution], None], message: str, kind: str, request
) -> None:
    scenario: ProblemScenario = request.getfixturevalue(f"{kind}_scenario")
    solution = ConstructiveHeuristic().solve(scenario)
    solution.validate_solution_feasibility()
    break_rule(solution)
    with pytest.raises(SolutionFeasibilityError, match=message):
        solution.validate_solution_feasibility()


def test_passenger_must_be_delivered(passenger_scenario) -> None:
    solution = ConstructiveHeuristic().solve(passenger_scenario)
    journey = _used_journey(solution)
    r_name = journey.assigned_requests[-1]
    _, delivery = passenger_scenario.network.pickup_delivery_nodes(r_name)
    nodes = [n for n in journey.nodes if n.name != delivery.name]
    a_name = journey._agent_name
    broken = BaseJourney.new(passenger_scenario, a_name, nodes)
    broken._full_update(1)
    solution.agent_journeys[a_name] = broken
    with pytest.raises(SolutionFeasibilityError):
        solution.validate_solution_feasibility()


def test_station_copy_is_visited_at_most_once(freight_scenario) -> None:
    solution = ConstructiveHeuristic().solve(freight_scenario)
    a_name = _used_journey(solution)._agent_name
    _add_station(solution, a_name)
    solution.validate_solution_feasibility()
    other = next(a for a in solution.agent_journeys if a != a_name)
    _add_station(solution, other)
    with pytest.raises(SolutionFeasibilityError, match="more than once"):
        solution.validate_solution_feasibility()


def test_charging_takes_time(freight_scenario) -> None:
    solution = ConstructiveHeuristic().solve(freight_scenario)
    journey = _used_journey(solution)
    _add_station(solution, journey._agent_name)
    node = journey.node(-2)
    assert isinstance(node, StationSolutionNode)
    skipped = node.t_dep - node.t_arr
    node.t_dep -= skipped
    journey.node(-1).t_arr -= skipped
    journey.node(-1).t_dep -= skipped
    with pytest.raises(SolutionFeasibilityError):
        solution.validate_solution_feasibility()
