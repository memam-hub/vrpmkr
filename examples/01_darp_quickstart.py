"""
Example 01: DARP quickstart.

Generates a single Dial-a-Ride Problem (DARP) instance -- passenger requests, each
with a pickup and a delivery location and its own time window -- solves it with the
constructive heuristic (done automatically by generate_one), validates the
resulting solution, and produces the instance/solution plots (routes, timing, etc.).

Run: python examples/01_darp_quickstart.py
"""

from pathlib import Path

from evrpgen import (
    InstanceMaker,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)

OUTDIR = Path(__file__).parent / "output"
OUTDIR.mkdir(exist_ok=True)


def main() -> None:
    maker = InstanceMaker(seed=42)
    instance = maker.generate_one(
        size=ScenarioSize.S,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        stress=ScenarioStress.NORMAL,
        context=ProblemContext.DARP,  # the default; explicit here for clarity
    )

    print(f"Generated scenario: {instance.scenario.spec.name}")
    print(f"  requests: {len(instance.scenario.requests)}")
    print(f"  agents:   {len(instance.scenario.agents)}")
    print(f"  depots:   {list(instance.scenario.depots)}")

    # raises SolutionFeasibilityError if anything is wrong (SoC, load, time
    # windows, max_drive_time_h, ...); a clean run prints nothing here.
    instance.solution.validate_solution_feasibility()
    print("Solution is feasible.")
    print(f"  objective: {instance.solution.solution_info.objective:.2f}")

    instance.scenario.plot_network(
        show=False, outfile=str(OUTDIR / "01_darp_network.png")
    )
    instance.solution.plot_routes(
        show=False, outfile=str(OUTDIR / "01_darp_routes.png")
    )
    instance.solution.plot_load(show=False, outfile=str(OUTDIR / "01_darp_load.png"))
    instance.solution.plot_timing(
        legend=True, show=False, outfile=str(OUTDIR / "01_darp_timing.png")
    )
    instance.solution.plot_soc(
        legend=True, show=False, outfile=str(OUTDIR / "01_darp_soc.png")
    )
    print(f"Saved plots to {OUTDIR}/")


if __name__ == "__main__":
    main()
