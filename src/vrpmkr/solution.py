"""
The solution to a scenario: one journey per agent, plus solver information.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

from . import plotting
from .journey import BaseJourney
from .scenario import ProblemScenario
from .validation import validate_solution


class SolutionStatus(StrEnum):
    """Solution status: Unknown, Infeasible, Feasible, Optimal."""

    UNKNOWN = "Unknown"
    INFEASIBLE = "Infeasible"
    FEASIBLE = "Feasible"
    OPTIMAL = "Optimal"


@dataclass
class SolutionInfo:
    """
    Contains an overview of the solution information for reporting purposes.

    Attributes:
        status: Solution status (Unknown, Infeasible, Feasible, Optimal).
        solution_time: Time taken to reach the solution.
        objective: Objective function value.
        lower_bound: Lower bound of the objective (determined only when solved as MILP).
        upper_bound: Upper bound of the objective (determined only when solved as MILP).
        solver_name: Name of the solution algorithm (SolutionAlgorithm.name); empty if
            unknown.
        solver_options: Additional solver options used by the MILP.
    """

    status: SolutionStatus = SolutionStatus.UNKNOWN
    solution_time: float = 0.0
    objective: float = 1.0e38
    lower_bound: float = -1.0e38
    upper_bound: float = 1.0e38
    solver_name: str = ""
    solver_options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.status = SolutionStatus(self.status)

    @classmethod
    def from_dict(cls, data: dict) -> SolutionInfo:
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SolutionGenerationError(RuntimeError):
    """Raised when a solution algorithm cannot generate a feasible solution."""


@dataclass
class ProblemSolution:
    """
    The complete solution to a ProblemScenario: the journey of each agent (served
    requests, route, and visited nodes) and the solver information. It holds data
    only; see solvers for building one, validation for checking one, and plotting for
    drawing one.

    Attributes:
        scenario: The problem scenario.
        solution_info: Overview of the solution information.
        agent_journeys: Dict of BaseJourney objects, keyed by agent names.
    Properties:
        scenario_name: The problem scenario name.
    """

    scenario: ProblemScenario
    solution_info: SolutionInfo = field(default_factory=SolutionInfo)
    agent_journeys: dict[str, BaseJourney] = field(default_factory=dict)

    @property
    def scenario_name(self) -> str:
        """Inferred property: scenario name."""
        return self.scenario.spec.name

    @classmethod
    def from_routes(
        cls, scenario: ProblemScenario, routes: Mapping[str, Sequence[str]]
    ) -> ProblemSolution:
        """
        Build a solution from the node names that each agent visits, in order. Times,
        loads, SoC, and the objective are computed; see BaseJourney.from_route. The
        result is not checked for feasibility, so its status stays Unknown.

        Args:
            scenario: The problem scenario.
            routes: Visited node names per agent name, without the start and the depot.
                Agents that are left out stay unused.
        """
        unknown = set(routes) - set(scenario.agents)
        if unknown:
            raise ValueError(f"unknown agents: {sorted(unknown)}")
        journeys = {
            a_name: BaseJourney.from_route(scenario, a_name, routes.get(a_name, ()))
            for a_name in scenario.agents
        }
        objective, _, _ = scenario.evaluate_objective(journeys)
        return cls(
            scenario=scenario,
            solution_info=SolutionInfo(objective=objective),
            agent_journeys=journeys,
        )

    @classmethod
    def from_dict(cls, data: dict, scenario: ProblemScenario) -> ProblemSolution:
        """
        Reconstruct a ProblemSolution from serialized dictionaries and a scenario.

        Args:
            data: Dict solution data with (solution_info) and (agent_journeys).
            scenario: Problem scenario.
        """
        return cls(
            scenario=scenario,
            solution_info=SolutionInfo.from_dict(data.get("solution_info", {})),
            agent_journeys={
                k: BaseJourney.from_dict(v, scenario_in=scenario, agent_name_in=k)
                for k, v in data.get("agent_journeys", {}).items()
            },
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable solution representation without scenario data."""
        return {
            "scenario_name": self.scenario_name,
            "solution_info": self.solution_info.to_dict(),
            "agent_journeys": {k: v.to_dict() for k, v in self.agent_journeys.items()},
        }

    def validate_solution_feasibility(self, tol: float = 1.0e-6) -> None:
        """
        Raise SolutionFeasibilityError if the solution is infeasible. See
        validation.validate_solution.
        """
        validate_solution(self, tol)

    def plot_routes(
        self,
        legend: bool = False,
        show: bool = True,
        outfile: str = "",
        numbers: bool | None = None,
    ) -> None:
        """Plot the agent routes over the network. See plotting.plot_routes."""
        plotting.plot_routes(self, legend, show, outfile, numbers)

    def plot_timing(
        self, legend: bool = False, show: bool = True, outfile: str = ""
    ) -> None:
        """Plot visits against the request time windows. See plotting.plot_timing."""
        plotting.plot_timing(self, legend=legend, show=show, outfile=outfile)

    def plot_soc(
        self, legend: bool = False, show: bool = True, outfile: str = ""
    ) -> None:
        """Plot the SoC of all agents over time. See plotting.plot_soc."""
        plotting.plot_soc(self, legend=legend, show=show, outfile=outfile)

    def plot_load(
        self, legend: bool = False, show: bool = True, outfile: str = ""
    ) -> None:
        """Plot the load of all agents over time. See plotting.plot_load."""
        plotting.plot_load(self, legend=legend, show=show, outfile=outfile)
