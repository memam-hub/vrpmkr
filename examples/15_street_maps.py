"""
Example 15: Street maps.

By default, agents travel in straight lines. With streets=, a road network is generated
instead: all locations are on its streets, and distances and travel times are those of
the fastest routes. This example:

    1. Generates the same kind of instance in straight lines and in each kind of town.
    2. Draws the street maps, with the route of the first agent on each.

Run: python examples/15_street_maps.py
"""

import itertools
from pathlib import Path

import matplotlib.pyplot as plt

from vrpmkr import (
    InstanceMaker,
    NodeType,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
    StreetPreset,
)

OUTDIR = Path(__file__).parent / "output" / "15_street_maps"
COLORS = {NodeType.final: "black", NodeType.station: "tab:green"}


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    maker = InstanceMaker(seed=7)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4))
    axis = iter(axes)
    for streets in (None, *StreetPreset):
        instance = maker.generate_one(
            size=ScenarioSize.M,
            type=ScenarioType.RANDOM,
            arrival=ScenarioArrival.INCREASING,
            timing=ScenarioTiming.LOOSE,
            stress=ScenarioStress.NORMAL,
            context=ProblemContext.VRPL,
            streets=streets,
        )
        instance.solution.validate_solution_feasibility()
        network = instance.scenario.network
        route = [n.name for n in instance.solution.agent_journeys["agent_1"].nodes]
        trips = list(itertools.pairwise(route))
        distance_km = sum(network.dist(a, b) for a, b in trips) / 1_000.0
        minutes = sum(network.time(a, b) for a, b in trips)
        print(
            f"{streets or 'straight lines'}: {len(instance.scenario.agents)} agents; "
            f"agent_1 drives {distance_km:.1f} km in {minutes:.0f} min"
        )
        if network.streets is None:
            continue

        ax = next(axis)
        network.streets.plot(ax)
        for beg, end in trips:
            a, b = network.node(beg).location, network.node(end).location
            ax.plot(*zip(*network.streets.route(a, b).points, strict=True), c="crimson")
        for node in network.nodes:
            if node.type != NodeType.initial:
                ax.scatter(
                    *node.location, color=COLORS.get(node.type, "tab:blue"), s=30
                )
        ax.set_title(streets.value)
        ax.axis("off")
    fig.tight_layout()
    path = OUTDIR / "street_maps.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"Saved the maps to {path}")


if __name__ == "__main__":
    main()
