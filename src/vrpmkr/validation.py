"""
Feasibility validation of a complete solution, whichever algorithm produced it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .core import PassengerRequest
from .journey import RequestSolutionNode, StationSolutionNode
from .network import NodeType

if TYPE_CHECKING:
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
    Validate route continuity, loads, capacity, SoC, station compatibility, and served
    requests.

    Args:
        tol: Optional. Tolerance for floating-point comparisons. Default is 1e-6.

    Raises:
        SolutionFeasibilityError: If the solution is infeasible.
    """
    served: list[str] = []
    for a_name, journey in solution.agent_journeys.items():
        if a_name not in solution.scenario.agents:
            raise SolutionFeasibilityError(f"unknown agent {a_name}")
        agent = solution.scenario.agents[a_name]
        visited_nodes = journey.nodes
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
                if not agent.can_use_station(station):
                    raise SolutionFeasibilityError(
                        f"{a_name} cannot use station kind {station.kind!r} at "
                        f"{node.name}"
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
            if elapsed_min > (agent.max_drive_time_h * 60.0) + tol:
                raise SolutionFeasibilityError(f"{a_name} exceeds its max_drive_time_h")
        served.extend(journey.assigned_requests)
    if sorted(served) != sorted(solution.scenario.requests):
        raise SolutionFeasibilityError(
            "solution does not serve every request exactly once"
        )
