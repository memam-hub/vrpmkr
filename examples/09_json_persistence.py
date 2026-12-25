"""
Example 09: JSON persistence.

An instance can be shared in two ways:
  - instance.to_json(path) / ProblemInstance.from_json(path): the complete scenario and
    solution. Loads in every version that knows the format.
  - instance.recipe().save(path) / InstanceMaker.from_recipe(path): a small file with the
    seed and all settings, from which the same instance is generated again. A checksum
    proves that it is the same one.

Run: python examples/09_json_persistence.py
"""

from pathlib import Path

from vrpmkr import (
    InstanceMaker,
    ProblemContext,
    ProblemInstance,
    ScenarioArrival,
    ScenarioSize,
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

    # 2) recipe: generate the same instance again
    recipe_path = instance.recipe().save(OUTDIR / "09_instance.recipe.json")
    recreated = InstanceMaker.from_recipe(recipe_path)
    assert recreated.scenario.to_dict() == instance.scenario.to_dict()
    assert recreated.solution.to_dict() == instance.solution.to_dict()
    sizes = [Path(file).stat().st_size / 1024 for file in (path, recipe_path)]
    print(
        f"Recipe (InstanceMaker.from_recipe): OK, {sizes[1]:.1f} of {sizes[0]:.1f} kB"
    )


if __name__ == "__main__":
    main()
