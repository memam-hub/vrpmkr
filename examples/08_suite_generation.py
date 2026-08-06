"""
Example 08: balanced, reproducible suite generation.

generate_suite() sweeps spatial type, arrival pattern, timing tightness, and
stress-testing for a given context/size, deriving reproducible per-scenario
seeds from one base_seed. This example generates a small suite (kept small so
the example runs quickly), writes JSON + plots per scenario under
examples/output/08_suite/, and a merged manifest, then prints a short summary
table.

It also shows customizing InstanceMaker.size_ranges -- a validated property,
not a raw dict -- before calling generate_suite, so every scenario in the
suite samples from your own (max_agents, requests, stations, duplicates)
ranges instead of the built-in defaults.

Run: python examples/08_suite_generation.py
"""

from pathlib import Path

from evrpgen import (
    InstanceMaker,
    ProblemContext,
    RequestKind,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)

OUTDIR = Path(__file__).parent / "output" / "08_suite"


def main() -> None:
    maker = InstanceMaker(seed=123)

    # size_ranges is nested by RequestKind (PASSENGER = DARP-like, FREIGHT =
    # VRP-like), since a DARP request creates 2 network nodes (pickup +
    # delivery) vs. a freight request's 1 -- keeping "the same size tier"
    # roughly comparable in graph complexity across contexts. The getter
    # returns a deep copy, so it's safe to mutate in place before assigning
    # it back; the setter re-validates on assignment (exact keys, (low, high)
    # tuples with low <= high) -- a malformed edit raises immediately here,
    # not partway through a later generate_suite() run.
    custom_ranges = maker.size_ranges
    custom_ranges[RequestKind.FREIGHT][ScenarioSize.S] = {
        "max_agents": (3, 5),  # a bit more headroom than built-in (2, 4)
        "requests": (12, 18),  # a bit more demand than built-in (10, 16)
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
    print(f"\nSaved per-scenario JSON + manifest under {OUTDIR}/")

    # ProblemInstance.plot() is the convenience method generate_suite calls
    # internally when plots=True. It generates all five plots (network, routes,
    # timing, soc, load) in one call, with filenames derived from the scenario's
    # own name, and returns the dict of paths it wrote.
    single = maker.generate_one(
        size=ScenarioSize.XS,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        stress=ScenarioStress.NORMAL,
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
