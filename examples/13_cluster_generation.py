"""
Example 13: cluster generation and diagnostics.

evrpgen's CLUSTERED/MIXED spatial families place demand around a handful of
sampled cluster centers rather than uniformly across the grid (RANDOM),
modeling e.g., neighborhood-concentrated deliveries or ride-hail hotspots.
plot_cluster_diagnostic() visualizes that cluster geometry directly --
sampled depots, cluster centers with their 1-sigma and truncation-sigma
circles, and example demand-location draws -- across several independent
seeds, WITHOUT building a full scenario (no requests/stations/agents are
actually generated). This is the fast way to sanity-check cluster count,
size, separation, and weighting, especially after changing the sampling
logic -- much quicker than a full generate_one() call per seed.

This example runs the diagnostic for both CLUSTERED and MIXED (which adds a
partial RANDOM mix on top of the same clusters, via a sampled mix_ratio),
then generates one real CLUSTERED scenario and plots its actual resulting
network, so you can see both the abstract geometry and a concrete instance
built from it side by side.

Run: python examples/13_cluster_generation.py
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

OUTDIR = Path(__file__).parent / "output" / "13_clusters"


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    maker = InstanceMaker(seed=7)

    # Diagnostic-only views: cluster geometry across 6 independent seeds per
    # plot, no full scenario built at all.
    maker.plot_cluster_diagnostic(
        type=ScenarioType.CLUSTERED,
        stress=ScenarioStress.NORMAL,
        nr_requests=25,
        nr_depots=2,
        nr_samples=6,
        nr_draws=300,
        base_seed=7,
        show=False,
        outfile=str(OUTDIR / "13_clustered_diagnostic.png"),
    )
    maker.plot_cluster_diagnostic(
        type=ScenarioType.MIXED,
        stress=ScenarioStress.NORMAL,
        nr_requests=25,
        nr_depots=2,
        nr_samples=6,
        nr_draws=300,
        base_seed=7,
        show=False,
        outfile=str(OUTDIR / "13_mixed_diagnostic.png"),
    )
    # STRESS mode uses a smaller cluster sigma (a more concentrated demand
    # pocket) and biases cluster centers away from every depot -- worth
    # comparing directly against the NORMAL panel above.
    maker.plot_cluster_diagnostic(
        type=ScenarioType.CLUSTERED,
        stress=ScenarioStress.STRESS,
        nr_requests=25,
        nr_depots=2,
        nr_samples=6,
        nr_draws=300,
        base_seed=7,
        show=False,
        outfile=str(OUTDIR / "13_clustered_stress_diagnostic.png"),
    )
    print(f"Saved cluster diagnostics to {OUTDIR}/")

    # A real generated CLUSTERED scenario, for contrast: the diagnostics
    # above show abstract cluster geometry across many seeds; this shows
    # what one actual instance's resulting network looks like, requests and
    # all.
    instance = maker.generate_one(
        size=ScenarioSize.M,
        type=ScenarioType.CLUSTERED,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        stress=ScenarioStress.NORMAL,
        context=ProblemContext.VRPB,
        nr_depots=2,
        seed=7,
    )
    instance.solution.validate_solution_feasibility()
    instance.scenario.plot_network(
        show=False, outfile=str(OUTDIR / "13_clustered_network.png")
    )
    print(f"Generated {instance.scenario.spec.name} and saved its network plot.")


if __name__ == "__main__":
    main()
