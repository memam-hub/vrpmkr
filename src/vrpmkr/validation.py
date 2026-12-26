"""
Feasibility validation of a complete solution, whichever algorithm produced it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .core import PassengerRequest
from .journey import BaseJourney, RequestSolutionNode, StationSolutionNode
from .network import NodeType

if TYPE_CHECKING:
    from .scenario import ProblemScenario
    from .solution import ProblemSolution


class SolutionFeasibilityError(RuntimeError):
    """
    Raised when a stored solution fails feasibility validation. Examples include:
        Starting at an incorrect initial node.
        Cycles/Loops detected in the travel routes.
        Load mismatch at request nodes.
        Incomplete routes terminating before hubs.
    """


def validate_solution(solution: ProblemSolution, tol: float = 1.0e-6) -> None:
    """
    Validate a solution without trusting the algorithm behind it: route ends and
    continuity, times, loads, capacity, SoC, stations, limits, and served requests.

    Args:
        tol: Optional. Tolerance for floating-point comparisons. Default is 1e-6.

    Raises:
        SolutionFeasibilityError: If the solution is infeasible.
    """
    served: list[str] = []
    used_copies: set[str] = set()
    for a_name, journey in solution.agent_journeys.items():
        if a_name not in solution.scenario.agents:
            raise SolutionFeasibilityError(f"unknown agent {a_name}")
        agent = solution.scenario.agents[a_name]
        visited_nodes = journey.nodes
        if visited_nodes:
            _validate_route_ends(solution.scenario, a_name, journey, tol)
        on_board: dict[str, float] = {}  # departure from the pickup, by request
        load_curr = visited_nodes[0].load_arr if visited_nodes else 0.0
        for idx, node in enumerate(visited_nodes):
            if node.load_arr != load_curr:
                raise SolutionFeasibilityError(
                    f"arrival load mismatch for {a_name} at {node.name}"
                )
            if not agent.can_carry(node.load_arr):
                raise SolutionFeasibilityError(
                    f"arrival load exceeds capacity for {a_name} at {node.name}"
                )
            if not agent.can_carry(node.load_dep):
                raise SolutionFeasibilityError(
                    f"departure load exceeds capacity for {a_name} at {node.name}"
                )
            if isinstance(node, RequestSolutionNode):
                request = solution.scenario.requests[node.request_name]
                _validate_service(solution.scenario, a_name, node, tol)
                if node.type == NodeType.pickup:
                    on_board[node.request_name] = node.t_dep
                elif node.type == NodeType.delivery:
                    if node.request_name not in on_board:
                        raise SolutionFeasibilityError(
                            f"{a_name} delivers {node.request_name} before its pickup"
                        )
                    t_board = on_board.pop(node.request_name)
                    ride_time = node.t_arr + node.t_wtg - t_board
                    limit = solution.scenario.ride_time_limit(a_name, node.request_name)
                    if ride_time > limit + tol:
                        raise SolutionFeasibilityError(
                            f"{node.request_name} is on board of {a_name} for "
                            f"{ride_time:.1f} min instead of at most {limit:.1f} min"
                        )
                    served.append(node.request_name)
                else:
                    served.append(node.request_name)
                if isinstance(request, PassengerRequest):
                    load_factor = 1.0 if node.type == NodeType.pickup else -1.0
                    load_delta = load_factor * request.load_psg
                else:
                    load_delta = request.net_load_delta
                    if node.load_arr + tol < request.load_delivery:
                        raise SolutionFeasibilityError(
                            f"{a_name} delivers more than it carries at "
                            f"{node.name} (freight delivery-before-pickup "
                            "order violated)"
                        )
                if node.load_dep != (node.load_arr + load_delta):
                    raise SolutionFeasibilityError(
                        f"load transition mismatch for {a_name} at {node.name}"
                    )
            else:
                if node.load_dep != node.load_arr:
                    raise SolutionFeasibilityError(
                        f"load transition mismatch for {a_name} at {node.name}"
                    )
            if min(node.soc_arr, node.soc_dep) < agent.soc_min - tol:
                raise SolutionFeasibilityError(
                    f"SoC below minimum for {a_name} at {node.name}"
                )
            if isinstance(node, StationSolutionNode):
                station = solution.scenario.stations[node.cs_name]
                may_charge = solution.scenario.limits.allows_charging_with_passengers
                if on_board and not may_charge:
                    raise SolutionFeasibilityError(
                        f"{a_name} visits {node.name} with passengers on board"
                    )
                if not agent.can_use_station(station):
                    raise SolutionFeasibilityError(
                        f"{a_name} cannot use station kind {station.kind!r} at "
                        f"{node.name}"
                    )
                if node.name in used_copies:
                    raise SolutionFeasibilityError(
                        f"station copy {node.name} is visited more than once"
                    )
                used_copies.add(node.name)
                if solution.scenario.network.node(node.name).creator != node.cs_name:
                    raise SolutionFeasibilityError(
                        f"{node.name} does not belong to {node.cs_name}"
                    )
                if (
                    node.t_dep + tol
                    < node.t_arr + node.charge_time + agent.service_time
                ):
                    raise SolutionFeasibilityError(
                        f"{a_name} leaves {node.name} before charging ends"
                    )
                soc_exp = station.replenish_value(node.soc_arr, node.charge_time)
                if abs(node.soc_dep - soc_exp) > tol:
                    raise SolutionFeasibilityError(
                        f"charging value mismatch for {a_name} at {node.name}"
                    )
            elif abs(node.soc_dep - node.soc_arr) > tol:
                raise SolutionFeasibilityError(
                    f"unexpected SoC change for {a_name} at {node.name}"
                )
            if idx > 0:
                n_prev = visited_nodes[idx - 1]
                t_exp, soc_exp = solution.scenario.travel_arc(
                    a_name,
                    n_prev.name,
                    node.name,
                    n_prev.t_dep,
                    n_prev.soc_dep,
                    n_prev.load_dep,
                )
                if abs(node.t_arr - t_exp) > tol:
                    raise SolutionFeasibilityError(
                        f"arrival time mismatch for {a_name} at {node.name}"
                    )
                if abs(node.soc_arr - soc_exp) > tol:
                    raise SolutionFeasibilityError(
                        f"arrival SoC mismatch for {a_name} at {node.name}"
                    )  # disable for MILP if necessary
            load_curr = node.load_dep
        if visited_nodes:
            elapsed_min = visited_nodes[-1].t_arr - visited_nodes[0].t_dep
            if elapsed_min > (agent.max_shift_h * 60.0) + tol:
                raise SolutionFeasibilityError(f"{a_name} exceeds its max_shift_h")
            cost = sum(solution.scenario.agent_costs(a_name, visited_nodes).values())
            if agent.max_cost is not None and cost > agent.max_cost + tol:
                raise SolutionFeasibilityError(f"{a_name} exceeds its max_cost")
        if on_board:
            raise SolutionFeasibilityError(
                f"{a_name} never delivers {sorted(on_board)}"
            )
    if sorted(served) != sorted(solution.scenario.requests):
        raise SolutionFeasibilityError(
            "solution does not serve every request exactly once"
        )


def _validate_route_ends(
    scenario: ProblemScenario, a_name: str, journey: BaseJourney, tol: float
) -> None:
    """Check that a journey starts at its agent, as it is, and ends at its depot."""
    if not journey.is_valid:
        raise SolutionFeasibilityError(
            f"route of {a_name} must start at the agent, end at a depot, and not visit "
            "two stations in a row"
        )
    agent = scenario.agents[a_name]
    first, last = journey.node(0), journey.node(-1)
    if first.name != scenario.network.single_node(a_name).name:
        raise SolutionFeasibilityError(f"{a_name} starts at {first.name}")
    if last.name != scenario.network.single_node(agent.depot_name).name:
        raise SolutionFeasibilityError(
            f"{a_name} ends at {last.name} instead of {agent.depot_name}"
        )
    if abs(first.soc_dep - agent.soc_beg) > tol:
        raise SolutionFeasibilityError(f"{a_name} does not start with its own SoC")
    closing_time = scenario.depots[agent.depot_name].closing_time
    if closing_time is not None and last.t_arr > closing_time + tol:
        raise SolutionFeasibilityError(f"{a_name} returns after {last.name} closes")
    if first.t_dep < -tol:
        raise SolutionFeasibilityError(f"{a_name} departs before t = 0")


def _validate_service(
    scenario: ProblemScenario, a_name: str, node: RequestSolutionNode, tol: float
) -> None:
    """Check that a visit belongs to its request, is long enough, and reports delay."""
    if scenario.network.node(node.name).creator != node.request_name:
        raise SolutionFeasibilityError(
            f"{node.name} does not belong to {node.request_name}"
        )
    request = scenario.requests[node.request_name]
    if not isinstance(request, PassengerRequest):
        early, late = request.tw_early, request.tw_late
    elif node.type == NodeType.pickup:
        early, late = request.tw_pickup_early, request.tw_pickup_late
    else:
        early, late = request.tw_delivery_early, request.tw_delivery_late
    start = node.t_arr + node.t_wtg
    if node.t_dep + tol < start + request.service_time:
        raise SolutionFeasibilityError(
            f"{a_name} leaves {node.name} before service ends"
        )
    if node.t_dly + tol < start - late or start + tol < early:
        raise SolutionFeasibilityError(
            f"{a_name} reports too little delay or waiting at {node.name}"
        )
    if not scenario.limits.allows_delay(max(0.0, start - late), tol):
        raise SolutionFeasibilityError(
            f"{a_name} is {start - late:.1f} min late at {node.name}"
        )
