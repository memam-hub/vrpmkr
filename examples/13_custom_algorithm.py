"""
Example 13: a custom solution algorithm.

Shows how to plug your own algorithm into the package:

    1. Subclass SolutionAlgorithm, set its name, and implement solve(scenario).
    2. Run it with ProblemInstance.solve_with(algorithm), which validates the result,
       recomputes the objective, and stores the solution.

RelocateSearch is a small local search. It starts from the built-in heuristic, then
repeatedly moves a random request to a random position of another route, and keeps the
move if the objective drops. It works in every problem context, because the journeys
compute times, loads, and SoC, and refuse infeasible moves.

If your algorithm already knows its routes, there is a shorter way: return
ProblemSolution.from_routes(scenario, {"agent_1": ["s_3", "s_1"], ...}). For an external
solver, see 12_pyvrp_roundtrip.py.

Run: python examples/13_custom_algorithm.py
"""

import random
from pathlib import Path

from vrpmkr import (
    ConstructiveHeuristic,
    InstanceMaker,
    ProblemContext,
    ProblemScenario,
    ProblemSolution,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
    SolutionAlgorithm,
)

OUTDIR = Path(__file__).parent / "output" / "13_custom_algorithm"


class RelocateSearch(SolutionAlgorithm):
    """Local search that moves one request at a time to another route."""

    name = "RelocateSearch"

    def __init__(self, iterations: int, seed: int) -> None:
        self.iterations = iterations
        self.seed = seed

    def solve(self, scenario: ProblemScenario) -> ProblemSolution:
        rng = random.Random(self.seed)
        solution = ConstructiveHeuristic().solve(scenario)
        journeys = solution.agent_journeys
        best, _, _ = scenario.evaluate_objective(journeys)
        for _ in range(self.iterations):
            a_from = rng.choice([a for a, j in journeys.items() if not j.is_unused])
            a_to = rng.choice(list(journeys))
            if a_from == a_to:
                continue
            # work on copies, so that a rejected move changes nothing
            source, target = journeys[a_from].copy(), journeys[a_to].copy()
            r_name = rng.choice(source.assigned_requests)
            position = rng.randrange(1, len(target.route))
            if not source.remove_request(r_name):
                continue
            if not target.insert_request(r_name, position):
                continue
            candidate = journeys | {a_from: source, a_to: target}
            objective, _, _ = scenario.evaluate_objective(candidate)
            if objective < best:
                best, journeys = objective, candidate
        return ProblemSolution(scenario=scenario, agent_journeys=journeys)


def main() -> None:
    algorithm = RelocateSearch(iterations=2_000, seed=1)
    for context in (ProblemContext.DARP, ProblemContext.VRPL):
        instance = InstanceMaker(seed=7).generate_one(
            size=ScenarioSize.L if context == ProblemContext.DARP else ScenarioSize.M,
            type=ScenarioType.RANDOM,
            arrival=ScenarioArrival.INCREASING,
            timing=ScenarioTiming.LOOSE,
            stress=ScenarioStress.NORMAL,
            context=context,
        )
        built_in = instance.solution.solution_info
        custom = instance.solve_with(algorithm).solution_info
        journeys = instance.solution.agent_journeys.values()
        used = sum(not journey.is_unused for journey in journeys)
        print(
            f"{instance.scenario.spec.name}: {len(instance.scenario.requests)} requests"
        )
        for info in (built_in, custom):
            print(f"    {info.solver_name:<15} objective {info.objective:8.2f}")
        print(f"    {used} of {len(journeys)} agents used")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    instance.solution.plot_routes(show=False, outfile=str(OUTDIR / "13_routes.png"))
    print(f"Saved the last routes to {OUTDIR}/")


if __name__ == "__main__":
    main()
