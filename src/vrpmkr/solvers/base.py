"""
The interface of every solution algorithm.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from ..scenario import ProblemScenario
from ..solution import ProblemSolution


class SolutionAlgorithm(ABC):
    """
    A solution algorithm: turns a scenario into a solution.

    Subclass it, set name, and implement solve; then run it on an instance with
    ProblemInstance.solve_with, which checks the result. An algorithm may build its
    solution in three ways, from simple to flexible:
      - ProblemSolution.from_routes: give the node names that each agent visits;
        times, loads, and SoC are computed.
      - BaseJourney.from_route, then insert_request, insert_station, remove_request,
        and remove_station: change routes step by step (e.g., for a local search).
      - ProblemSolution(...) with journeys built from solution nodes: full control over
        every value (e.g., for importing a MILP solution).

    Attributes:
        name: Name of the algorithm, stored as SolutionInfo.solver_name.
    """

    name: ClassVar[str]

    def supports(self, scenario: ProblemScenario) -> bool:
        """
        Whether the algorithm can handle a scenario, e.g., its problem context. Override
        it for an algorithm that covers only some scenarios. Defaults to True.

        Args:
            scenario: The problem scenario.
        """
        return True

    @abstractmethod
    def solve(self, scenario: ProblemScenario) -> ProblemSolution:
        """
        Solve a scenario. The scenario, including its fleet, must not be changed; agents
        may stay unused.

        Args:
            scenario: The problem scenario.

        Returns:
            ProblemSolution: A solution that serves every request.

        Raises:
            SolutionGenerationError: If no feasible solution is found.
        """
