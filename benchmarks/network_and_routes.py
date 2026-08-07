"""
Generate the network and route screenshots in the root README. Added for bookkeeping.

Run: python benchmarks/network_and_routes.py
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

OUTDIR = Path(__file__).parent / "output" / "figures"


def main() -> None:
    maker = InstanceMaker(seed=1)
    instance = maker.generate_one(
        size=ScenarioSize.L,
        type=ScenarioType.CLUSTERED,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        stress=ScenarioStress.NORMAL,
        context=ProblemContext.DARP,
        nr_depots=2,
        seed=1,
    )
    instance.solution.validate_solution_feasibility()
    print(
        f"Generated {instance.scenario.spec.name}: "
        f"{instance.scenario.generation_data['nr_agents']} agents, "
        f"{instance.scenario.generation_data['nr_requests']} requests."
    )

    OUTDIR.mkdir(parents=True, exist_ok=True)
    instance.scenario.plot_network(
        legend=True, show=False, outfile=str(OUTDIR / "network_example.png")
    )
    instance.solution.plot_routes(
        legend=True, show=False, outfile=str(OUTDIR / "routes_example.png")
    )
    print(f"saved network_example.png and routes_example.png to {OUTDIR}/")


if __name__ == "__main__":
    main()
