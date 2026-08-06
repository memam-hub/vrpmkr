"""
Example 09: JSON persistence.

A ProblemInstance (scenario + solution) round-trips through JSON in two ways:
  - instance.to_json(path) / ProblemInstance.from_json(path): a direct,
    self-contained dump/load of exactly this instance.
  - InstanceMaker.load_from_json(path): re-generates the instance from its
    recorded (size, type, arrival, timing, stress, index, seed, context,
    nr_depots) instead of reading back the raw scenario/solution -- useful to
    confirm a scenario is still reproducible from its parameters alone.

Run: python examples/09_json_persistence.py
"""

from pathlib import Path

from evrpgen import (
    InstanceMaker,
    ProblemContext,
    ProblemInstance,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)

OUTDIR = Path(__file__).parent / "output"
OUTDIR.mkdir(exist_ok=True)


def main() -> None:
    maker = InstanceMaker(seed=99)
    instance = maker.generate_one(
        size=ScenarioSize.XS,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        stress=ScenarioStress.NORMAL,
        context=ProblemContext.VRPPD,
    )
    path = OUTDIR / "09_instance.json"
    instance.to_json(str(path))
    print(f"Saved instance to {path}")

    # 1) direct round-trip: read back exactly this scenario + solution
    reloaded = ProblemInstance.from_json(str(path))
    reloaded.solution.validate_solution_feasibility()
    assert reloaded.scenario.spec.name == instance.scenario.spec.name
    print("Direct round-trip (ProblemInstance.from_json): OK")

    # 2) regenerate from recorded parameters (same seed -> identical scenario)
    regenerated = maker.load_from_json(str(path))
    regenerated.solution.validate_solution_feasibility()
    assert regenerated.scenario.spec.name == instance.scenario.spec.name
    assert (
        regenerated.solution.solution_info.objective
        == instance.solution.solution_info.objective
    )
    print("Regeneration from recorded parameters (InstanceMaker.load_from_json): OK")


if __name__ == "__main__":
    main()
