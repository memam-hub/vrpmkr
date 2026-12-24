"""
Example 14: E-VRPTW benchmark files.

Shows how to exchange instances in the text format of Schneider et al. (2014), which
other generators, such as SynthCharge, use as well:

    1. load_evrptw reads a file as a ProblemInstance (context VRPL, hard time windows).
       Units are kept: 1 km and 1 min stand for one unit of distance and time, and the
       objective is the total distance.
    2. save_evrptw writes an instance to a file. The format assumes a constant speed,
       linear energy use, and linear charging, so generated scenarios can only be saved
       as an approximation, which must be requested.

The original 92 instances are available at https://doi.org/10.17632/h3mrm5dhxw. Pass the
path of one of them to load it:

Run: python examples/14_evrptw_files.py [path/to/c101C5.txt]
"""

import sys
from pathlib import Path

from vrpmkr import (
    InstanceMaker,
    ProblemContext,
    ProblemInstance,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
    load_evrptw,
    save_evrptw,
)

OUTDIR = Path(__file__).parent / "output" / "14_evrptw"


def _report(instance: ProblemInstance) -> None:
    """Print the size of an instance and the result of the built-in algorithm."""
    scenario = instance.scenario
    print(
        f"{scenario.spec.name}: {len(scenario.requests)} customers, "
        f"{len(scenario.stations)} stations"
    )
    if not instance.solution.agent_journeys:
        print("    the built-in algorithm finds no solution; try your own")
        return
    print(
        f"    built-in algorithm: {len(scenario.agents)} agents, "
        f"objective {instance.solution.solution_info.objective:.2f}"
    )


def main() -> None:
    if len(sys.argv) > 1:
        _report(load_evrptw(sys.argv[1]))
        return

    generated = InstanceMaker(seed=1).generate_one(
        size=ScenarioSize.M,
        type=ScenarioType.CLUSTERED,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        stress=ScenarioStress.NORMAL,
        context=ProblemContext.VRPL,
    )
    _report(generated)
    path = OUTDIR / f"{generated.scenario.spec.name}.txt"
    save_evrptw(generated.scenario, path, approximate=True)
    print(f"Saved an approximation to {path}")

    loaded = load_evrptw(path)
    _report(loaded)
    names = loaded.scenario.generation_data["source_names"]
    print(f"    names in the file: request_1 is {names['request_1']}")


if __name__ == "__main__":
    main()
