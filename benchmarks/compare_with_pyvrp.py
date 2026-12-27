"""
Compare the built-in heuristic with PyVRP, a state-of-the-art solver.

Both solve the same freight pickups with hard time windows, straight lines, and no energy
(PyVRP knows no batteries), and get the same fleet. Prints a table with the driven distance
and the used vehicles, and saves it to output/data/compare_with_pyvrp.md.

Requires PyVRP: pip install -e ".[examples]"

Run: python benchmarks/compare_with_pyvrp.py
"""

import os
import runpy
import statistics
import time
from pathlib import Path

from vrpmkr import (
    ConstructiveHeuristic,
    EnergyConsumptionModel,
    FreightAgent,
    InstanceMaker,
    ProblemContext,
    ProblemSolution,
    ScenarioArrival,
    ScenarioLimits,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
)

_FAST = os.environ.get("VRPMKR_BENCHMARK_FAST") == "1"
ROOT = Path(__file__).parent
OUTFILE = ROOT / "output" / "data" / "compare_with_pyvrp.md"
NR_INSTANCES = 1 if _FAST else 4
SECONDS = (
    {ScenarioSize.S: 1.0}
    if _FAST
    else {
        ScenarioSize.S: 5.0,
        ScenarioSize.M: 10.0,
        ScenarioSize.L: 30.0,
        ScenarioSize.XL: 60.0,
        ScenarioSize.XXL: 120.0,
    }
)


def distance_and_vehicles(solution: ProblemSolution) -> tuple[float, int]:
    """The driven distance (km), and the number of used vehicles."""
    network = solution.scenario.network
    meters = sum(
        network.dist(first, second, name)
        for name, journey in solution.agent_journeys.items()
        for first, second in zip(journey.route, journey.route[1:], strict=False)
        if not journey.is_unused
    )
    used = sum(not j.is_unused for j in solution.agent_journeys.values())
    return meters / 1000, used


def main() -> None:
    example = runpy.run_path(str(ROOT.parent / "examples" / "12_pyvrp_roundtrip.py"))
    van = FreightAgent(
        location=(0.0, 0.0),
        node_idx=0,
        discharge_model_in=EnergyConsumptionModel.none(),
    )
    lines = [
        (
            "| Size | Stops | Distance, built-in (km) | Distance, PyVRP (km) | Difference "
            "| Vehicles, built-in | Vehicles, PyVRP | Time, built-in (s) | Time, PyVRP (s) |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for size, seconds in SECONDS.items():
        rows = []
        for seed in range(1, NR_INSTANCES + 1):
            instance = InstanceMaker(seed).generate_one(
                size,
                ScenarioType.RANDOM,
                ScenarioArrival.INCREASING,
                ScenarioTiming.LOOSE,
                context=ProblemContext.VRPB,
                agent_pool=[(van, "depot_1")],
                station_pool=[],
                limits=ScenarioLimits(max_delay_min=0.0),
            )
            ours = distance_and_vehicles(instance.solution)
            start = time.perf_counter()
            instance.solve_with(ConstructiveHeuristic())
            elapsed = time.perf_counter() - start
            algorithm = example["PyVRPAlgorithm"](max_runtime_s=seconds, seed=seed)
            theirs = distance_and_vehicles(instance.solve_with(algorithm))
            rows.append((len(instance.scenario.requests), *ours, *theirs, elapsed))
        stops, km, used, km_pyvrp, used_pyvrp, elapsed = map(
            statistics.mean, zip(*rows, strict=True)
        )
        lines.append(
            f"| {size} | {stops:.0f} | {km:,.0f} | {km_pyvrp:,.0f} "
            f"| {km / km_pyvrp - 1:+.0%} | {used:.1f} | {used_pyvrp:.1f} "
            f"| {elapsed:.2f} | {seconds:.0f} |"
        )
        print(lines[-1], flush=True)
    OUTFILE.parent.mkdir(parents=True, exist_ok=True)
    OUTFILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved {OUTFILE.name} to {OUTFILE.parent}/")


if __name__ == "__main__":
    main()
