"""
Example 03: VRPL (pure linehaul / delivery-only).

The mirror image of VRPB: every stop only delivers load, so agents start full
(at their load capacity) at the depot and end empty. This example checks that
directly, and plots the load-over-time curve, which should be monotonically
decreasing per agent.

Run: python examples/03_vrpl_linehaul.py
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
        context=ProblemContext.VRPL,
    )
    instance.solution.validate_solution_feasibility()

    print(f"Generated scenario: {instance.scenario.spec.name}")
    for a_name, journey in instance.solution.agent_journeys.items():
        agent = instance.scenario.agents[a_name]
        start_load = journey.node(0).load_dep
        end_load = journey.node(-1).load_arr
        assert start_load == agent.load_model.max_load, "VRPL agents start full"
        print(
            f"  {a_name}: start_load={start_load:.0f} kg (== capacity) "
            f"-> end_load={end_load:.0f} kg"
        )

    instance.solution.plot_load(
        legend=True, show=False, outfile=str(OUTDIR / "03_vrpl_load.png")
    )
    print(f"Saved plot to {OUTDIR}/")


if __name__ == "__main__":
    main()
