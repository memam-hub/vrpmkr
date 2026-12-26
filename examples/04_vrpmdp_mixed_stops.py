"""
Example 04: stops that deliver and pick up (VRPMDP).

Every stop first delivers, then picks up, within one time window. The example prints both
parts of one request, and plots the timing.

Run: python examples/04_vrpmdp_mixed_stops.py
"""

from pathlib import Path

from vrpmkr import (
    InstanceMaker,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
)

OUTDIR = Path(__file__).parent / "output"
OUTDIR.mkdir(exist_ok=True)


def main() -> None:
    maker = InstanceMaker(seed=3)
    instance = maker.generate_one(
        size=ScenarioSize.S,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        context=ProblemContext.VRPMDP,
    )
    instance.solution.validate_solution_feasibility()

    print(f"Generated scenario: {instance.scenario.spec.name}")
    r_name, request = next(iter(instance.scenario.requests.items()))
    print(f"  sample request {r_name!r}:")
    print(
        f"    delivers {request.load_delivery:.0f} kg "
        f"(service {request.service_time_delivery:.1f} min)"
    )
    print(
        f"    picks up {request.load_pickup:.0f} kg "
        f"(service {request.service_time_pickup:.1f} min)"
    )
    print(f"    total service time: {request.service_time:.1f} min")
    print(f"    time window: [{request.tw_early:.0f}, {request.tw_late:.0f}]")

    instance.solution.plot_timing(
        legend=True, show=False, outfile=str(OUTDIR / "04_vrpmdp_timing.png")
    )
    print(f"Saved plot to {OUTDIR}/")


if __name__ == "__main__":
    main()
