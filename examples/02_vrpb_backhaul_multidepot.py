"""
Example 02: VRPB (pure backhaul) with multiple depots.

VRPB requests are single-node freight stops that only pick up load (kg): every
agent starts empty at its depot and accumulates load as it visits stops,
returning to that same depot at the end. This example places 2 depots and
prints each agent's start/end carried load to show the backhaul accumulation
directly.

Run: python examples/02_vrpb_backhaul_multidepot.py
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
    maker = InstanceMaker(seed=7)
    instance = maker.generate_one(
        size=ScenarioSize.S,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        stress=ScenarioStress.NORMAL,
        context=ProblemContext.VRPB,
        nr_depots=2,
    )
    instance.solution.validate_solution_feasibility()

    print(f"Generated scenario: {instance.scenario.spec.name}")
    print(f"  depots: {list(instance.scenario.depots)}")
    for a_name, journey in instance.solution.agent_journeys.items():
        agent = instance.scenario.agents[a_name]
        start_load = journey.node(0).load_dep
        end_load = journey.node(-1).load_arr
        print(
            f"  {a_name} (depot={agent.depot_name}, "
            f"capacity={agent.load_model.max_load:.0f} kg): "
            f"start_load={start_load:.0f} kg -> end_load={end_load:.0f} kg"
        )

    instance.scenario.plot_network(
        show=False, outfile=str(OUTDIR / "02_vrpb_network.png")
    )
    instance.solution.plot_load(
        legend=True, show=False, outfile=str(OUTDIR / "02_vrpb_load.png")
    )
    print(f"Saved plots to {OUTDIR}/")


if __name__ == "__main__":
    main()
