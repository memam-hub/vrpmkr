"""
Example 04: VRPMDP (mixed delivery-then-pickup).

Every stop both delivers and picks up load, in that order, within a single
time window and a combined service time (service_time_delivery +
service_time_pickup). This example inspects a single FreightRequest to show
both components explicitly, then plots the timing diagram.

Run: python examples/04_vrpmdp_mixed_stops.py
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
    maker = InstanceMaker(seed=3)
    instance = maker.generate_one(
        size=ScenarioSize.S,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        stress=ScenarioStress.NORMAL,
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
