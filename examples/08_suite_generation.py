"""
Example 08: a balanced set of instances.

generate_suite() varies the spatial type, the arrival pattern, and the time windows, and
derives all seeds from one base_seed. This example first changes the numbers of requests
and agents (InstanceMaker.size_ranges), then generates a small set with its manifest, and
finally the same set again from its recipe.

Run: python examples/08_suite_generation.py
"""

from pathlib import Path

from vrpmkr import (
    InstanceMaker,
    ProblemContext,
    RequestKind,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
)

OUTDIR = Path(__file__).parent / "output" / "08_suite"


def main() -> None:
    maker = InstanceMaker(seed=123)

    # size_ranges returns a copy: change it, then assign it, which also checks the values
    custom_ranges = maker.size_ranges
    custom_ranges[RequestKind.FREIGHT][ScenarioSize.S] = {
        "max_agents": (3, 5),
        "requests": (12, 18),
        "stations": (0, 2),
        "duplicates": (0, 1),
    }
    maker.size_ranges = custom_ranges

    # set plots=True to generate plots for all generated suite instances
    manifest = maker.generate_suite(
        outdir=OUTDIR,
        base_seed=123,
        per_size=4,
        sizes=[ScenarioSize.XS, ScenarioSize.S],
        plots=False,
        validate=True,
        context=ProblemContext.VRPMDP,
        nr_depots=2,
    )

    nr_infeasible = sum(1 for row in manifest if not row["feasible"])
    print(f"Generated {len(manifest)} scenarios ({nr_infeasible} infeasible).")
    print(f"{'name':<28}{'requests':>10}{'agents':>8}{'attempts':>10}")
    for row in manifest:
        print(
            f"{row['name']:<28}{row['nr_requests']:>10}{row['nr_agents']:>8}"
            f"{row['attempts']:>10}"
        )
    print(f"\nSaved instances, manifest, and recipe under {OUTDIR}/")

    # the recipe alone is enough to generate all files again
    recipe = OUTDIR / "suite.recipe.json"
    again = InstanceMaker.suite_from_recipe(recipe, OUTDIR / "again")
    first = again[0]["instance_file"]
    assert (OUTDIR / "again" / first).read_bytes() == (OUTDIR / first).read_bytes()

    # plot() saves all five plots of one instance and returns their paths
    single = maker.generate_one(
        size=ScenarioSize.XS,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        context=ProblemContext.VRPMDP,
        nr_depots=2,
        seed=999,
    )
    plot_paths = single.plot(OUTDIR / "single_instance_plots")
    print(f"Generated {single.scenario.spec.name} and its full plot set via plot():")
    for kind, path in plot_paths.items():
        print(f"  {kind}: {path}")


if __name__ == "__main__":
    main()
