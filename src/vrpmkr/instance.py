"""
A problem instance: a scenario together with its solution.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Any

from .core import BaseAgent, BaseStation
from .journey import BaseJourney
from .recipe import InstanceRecipe, RecipeError, scenario_checksum
from .scenario import ProblemScenario
from .solution import ProblemSolution, SolutionStatus
from .solvers import ConstructiveHeuristic, SolutionAlgorithm
from .spec import ScenarioSize


class InstanceCompatibilityError(RuntimeError):
    """Raised when the instance scenario and solution scenario are incompatible."""


@dataclass
class ProblemInstance:
    """
    Container binding a ProblemScenario and a ProblemSolution.

    Attributes:
        scenario: The problem scenario.
        make_solution_in: Optional. True to make a feasible solution for the given
            scenario using the constructive heuristic; False otherwise. Default is True.
        solution_in: Optional. Solution to the problem scenario, used for import/export
            to JSON files.
        solution: Non-Init variable, is empty if make_solution is False and solution_in
            is not given.
    """

    scenario: ProblemScenario
    make_solution_in: InitVar[bool] = True
    solution_in: InitVar[ProblemSolution | None] = None
    solution: ProblemSolution = field(init=False)

    def __post_init__(
        self, make_solution_in: bool, solution_in: ProblemSolution | None
    ) -> None:
        """
        Prepare internal solution based on the given data.

        Args:
            make_solution_in: Optional. True to make a feasible solution for the given
                scenario using the constructive heuristic; False otherwise.
            solution_in: Optional. Solution to the problem scenario, used for data
                import/export to JSON files.
        """
        if solution_in is None and make_solution_in:
            self.solution = ConstructiveHeuristic().solve(self.scenario)
            return
        self.solution = ProblemSolution(scenario=self.scenario)
        if solution_in is None:
            return
        self.update_solution(solution_in)

    def update_solution(self, solution_in: ProblemSolution) -> None:
        """
        Update instance solution, if the scenario of the given solution is compatible.

        Args:
            solution_in: Problem solution, must be compatible with current instance
                scenario. Raises an error otherwise.
        """
        if self.scenario.spec.name != solution_in.scenario.spec.name:
            raise InstanceCompatibilityError(
                f"Incompatible scenario {self.scenario.spec.name}\n and solution {solution_in.scenario.spec.name} names."
            )
        self.solution.scenario = self.scenario
        self.solution.solution_info = copy.deepcopy(solution_in.solution_info)
        self.solution.agent_journeys = {
            a_name: BaseJourney.new(self.scenario, a_name, journey.nodes)
            for a_name, journey in solution_in.agent_journeys.items()
        }

    def solve_with(self, algorithm: SolutionAlgorithm) -> ProblemSolution:
        """
        Solve the scenario with the given algorithm, validate the result, and store it as
        the instance solution. The scenario, including its fleet, is not changed. If
        anything fails, the previous solution is kept.

        The objective is always recomputed, so that algorithms are compared on equal
        terms, and the solver name and solution time are recorded. An Unknown status
        becomes Feasible; any other status and the bounds are kept as given.

        Args:
            algorithm: The solution algorithm, built-in or custom.

        Returns:
            ProblemSolution: The stored solution.

        Raises:
            InstanceCompatibilityError: If the algorithm does not support the scenario,
                or returns a solution to another one.
            SolutionGenerationError: If the algorithm finds no feasible solution.
            SolutionFeasibilityError: If the returned solution is infeasible.
        """
        if not algorithm.supports(self.scenario):
            raise InstanceCompatibilityError(
                f"{algorithm.name} does not support {self.scenario.spec.name}"
            )
        t_beg = time.perf_counter()
        solution = algorithm.solve(self.scenario)
        solution_time = time.perf_counter() - t_beg
        if solution.scenario is not self.scenario:
            raise InstanceCompatibilityError(
                f"{algorithm.name} returned a solution to another scenario"
            )
        solution.validate_solution_feasibility()
        info = solution.solution_info
        info.objective, _, _ = self.scenario.evaluate_objective(solution.agent_journeys)
        info.solver_name = algorithm.name
        info.solution_time = solution_time
        if info.status == SolutionStatus.UNKNOWN:
            info.status = SolutionStatus.FEASIBLE
        self.solution = solution
        return solution

    def recipe(self) -> InstanceRecipe:
        """
        Return the recipe of this instance, from which InstanceMaker.from_recipe
        recreates its scenario and built-in solution. Also works after loading the
        instance from JSON.

        Raises:
            RecipeError: If the instance was not generated by InstanceMaker, or if its
                scenario was changed since.
        """
        data = self.scenario.generation_data.get("recipe")
        if data is None:
            raise RecipeError(
                f"{self.scenario.spec.name} has no recipe: it was not generated by "
                "InstanceMaker"
            )
        recipe = InstanceRecipe.from_dict(copy.deepcopy(data))
        if scenario_checksum(self.scenario) != recipe.checksum:
            raise RecipeError(
                f"{self.scenario.spec.name} was changed after its generation, so that "
                "its recipe no longer describes it"
            )
        return recipe

    def plot(self, outdir: str | Path, legend: bool | None = None) -> dict[str, str]:
        """
        Plot the scenario network and solution diagnostics.

        Args:
            outdir: Path of the output directory.
            legend: Optional. True to create a figure legend; False otherwise. Defaults
                to True for small scenario sizes (XS-L), False for (XL, XXL).

        Returns:
            Dict of generated plot files.
        """
        if legend is None:
            legend = True
            if self.scenario.spec.size in (ScenarioSize.XL, ScenarioSize.XXL):
                legend = False
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        base = outdir / self.scenario.spec.name

        network_path = str(base) + "_network.png"
        routes_path = str(base) + "_routes.png"
        timing_path = str(base) + "_timing.png"
        soc_path = str(base) + "_soc.png"
        load_path = str(base) + "_loads.png"

        self.scenario.plot_network(
            legend=legend,
            show=False,
            outfile=network_path,
        )
        self.solution.plot_routes(legend=legend, show=False, outfile=routes_path)
        self.solution.plot_timing(legend=legend, show=False, outfile=timing_path)
        self.solution.plot_soc(legend=legend, show=False, outfile=soc_path)
        self.solution.plot_load(legend=legend, show=False, outfile=load_path)

        return {
            "network_plot": network_path,
            "routes_plot": routes_path,
            "timing_plot": timing_path,
            "soc_plot": soc_path,
            "load_plot": load_path,
        }

    @classmethod
    def from_dict(
        cls,
        data: dict,
        agent_registry: dict[str, type[BaseAgent]] | None = None,
        station_registry: dict[str, type[BaseStation]] | None = None,
    ) -> ProblemInstance:
        """
        Reconstruct and validate a ProblemInstance from serialized dictionaries.

        Args:
            data: Serialized instance dict (from to_dict()).
            agent_registry: Optional extra agent_type -> class registry (e.g.
                an InstanceMaker's own registrations) for resolving custom
                agent classes; see ProblemScenario.from_dict.
            station_registry: Optional extra station_type -> class registry,
                analogous to agent_registry.
        """
        scenario = ProblemScenario.from_dict(
            data["scenario"], agent_registry, station_registry
        )
        solution = ProblemSolution.from_dict(
            data.get("solution", {}), scenario=scenario
        )
        instance = cls(scenario=scenario, solution_in=solution)
        if instance.solution.agent_journeys:
            instance.solution.validate_solution_feasibility()
        return instance

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable instance representation."""
        return {
            "scenario": self.scenario.to_dict(),
            "solution": self.solution.to_dict(),
        }

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        agent_registry: dict[str, type[BaseAgent]] | None = None,
        station_registry: dict[str, type[BaseStation]] | None = None,
    ) -> ProblemInstance:
        """
        Load the problem instance from a JSON file. Resolves built-in agent/
        station classes (PassengerAgent, FreightAgent, ChargingStation,
        BatterySwapStation, RefuelStation) automatically; pass
        agent_registry/station_registry (e.g., an InstanceMaker's own
        registrations) if the file contains custom classes -- or use
        InstanceMaker.load_instance_from_json(path) instead, which does this
        for you using that maker's own registries.

        Args:
            path: File path for importing.
            agent_registry: Optional extra agent_type -> class registry.
            station_registry: Optional extra station_type -> class registry.
        """
        with open(path, "r", encoding="utf-8") as file:
            return cls.from_dict(json.load(file), agent_registry, station_registry)

    def to_json(self, path: str | Path) -> str:
        """Export the problem instance to a JSON file and return the file path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            # a street map has too many numbers for one line each
            indent = 2 if self.scenario.network.streets is None else None
            json.dump(self.to_dict(), file, indent=indent)
        return str(path)
