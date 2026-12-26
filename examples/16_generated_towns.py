"""
Example 16: generated towns.

A TownStyle describes a kind of town, and every seed gives another map of it. This example
generates one instance for each of the three built-in styles, with requests in a few
neighborhoods or villages (CLUSTERED), and prints what the maps look like. It also changes
a style, and uses the same map for two instances. The plots show the land use of every
block, with the depot in an industrial area.

Run: python examples/16_generated_towns.py  (takes about 20 seconds)
"""

from dataclasses import replace
from pathlib import Path

from vrpmkr import (
    InstanceMaker,
    LandUse,
    ProblemContext,
    ProblemInstance,
    RoadClass,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
    StreetMap,
    TownStyle,
)

OUTDIR = Path(__file__).parent / "output"


def generate(streets: TownStyle | StreetMap, seed: int) -> ProblemInstance:
    instance = InstanceMaker(seed=seed).generate_one(
        ScenarioSize.S,
        ScenarioType.CLUSTERED,
        ScenarioArrival.OVERLAPPING,
        ScenarioTiming.TIGHT,
        context=ProblemContext.VRPL,
        streets=streets,
    )
    instance.solution.validate_solution_feasibility()
    return instance


def describe(town: StreetMap) -> str:
    main = sum(
        length
        for length, street in zip(town.lengths, town.streets)
        if street.road not in (RoadClass.STREET, RoadClass.LANE, RoadClass.COLLECTOR)
    )
    industry = sum(b.land_use == LandUse.INDUSTRIAL for b in town.blocks())
    return (
        f"{len(town.crossings)} crossings, {town.lengths.sum() / 1000:.0f} km of "
        f"streets, {main / 1000:.0f} km of them main roads, "
        f"{industry} industrial blocks"
    )


def main() -> None:
    OUTDIR.mkdir(exist_ok=True)
    styles = {
        "grid_city": TownStyle.grid_city(),
        "old_town": TownStyle.old_town(),
        "small_town": TownStyle.small_town(),
    }
    for name, style in styles.items():
        instance = generate(style, seed=1)
        town = instance.scenario.network.streets
        assert town is not None
        print(f"{name}: {describe(town)}")
        path = OUTDIR / f"16_{name}.png"
        instance.solution.plot_routes(legend=True, show=False, outfile=str(path))
        path = OUTDIR / f"16_{name}_land_use.png"
        instance.scenario.network.plot_network(
            legend=True, show=False, outfile=str(path)
        )
        # the recipe contains the style and the seed of the map, not the map itself
        instance.recipe().save(OUTDIR / f"16_{name}.recipe.json")

    # all settings of a style can be changed
    remote = replace(TownStyle.small_town(), nr_villages=(5, 5), has_highway=True)
    print(f"five villages and a highway: {describe(remote.make_map(seed=3))}")

    # one map for several instances
    town = TownStyle.small_town().make_map(seed=3)
    first, second = generate(town, seed=1), generate(town, seed=2)
    assert first.scenario.network.streets is second.scenario.network.streets


if __name__ == "__main__":
    main()
