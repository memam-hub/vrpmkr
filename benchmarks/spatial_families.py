"""
Compare the spatial types, without streets and on one generated old town.

Saves two figures to output/figures/:
  - spatial_families_freight.png: 100 freight stops.
  - spatial_families_rides.png: 50 rides, each with a pickup and a delivery location.

Run: python benchmarks/spatial_families.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from vrpmkr import (
    FreightRequest,
    InstanceMaker,
    PassengerRequest,
    ProblemContext,
    ProblemScenario,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
    TownStyle,
)

OUTDIR = Path(__file__).parent / "output" / "figures"
BLUE, ORANGE = "#1f5fbf", "#e65100"
MARKS = {
    "Stop": {"marker": "o", "color": BLUE, "markersize": 6},
    "Pickup": {"marker": "o", "color": BLUE, "markersize": 6},
    "Delivery": {"marker": "^", "color": "tab:green", "markersize": 7},
    "Charging station": {"marker": "P", "color": ORANGE, "markersize": 11},
    "Depot": {"marker": "s", "color": "black", "markersize": 10},
}
TITLES = {
    ScenarioType.RANDOM: "Random",
    ScenarioType.CLUSTERED: "Clustered",
    ScenarioType.MIXED: "Mixed",
}


def draw(ax: Axes, scenario: ProblemScenario) -> None:
    """Draw all locations of a scenario, on its map if it has one."""
    places: dict[str, list[tuple[float, float]]] = {name: [] for name in MARKS}
    for request in scenario.requests.values():
        if isinstance(request, FreightRequest):
            places["Stop"].append(request.location)
        elif isinstance(request, PassengerRequest):
            places["Pickup"].append(request.pickup_location)
            places["Delivery"].append(request.delivery_location)
    places["Charging station"] = [s.location for s in scenario.stations.values()]
    places["Depot"] = [d.location for d in scenario.depots.values()]
    for name, points in places.items():
        if points:
            ax.plot(
                *zip(*points),
                linestyle="",
                markeredgecolor="white",
                zorder=5,
                **MARKS[name],
            )
    corner, side = InstanceMaker.GRID_MIN, InstanceMaker.GRID_MAX
    if (town := scenario.network.streets) is not None:
        town.plot(ax)
        corner, side = 0, round(town.side_m)
    limits = (corner, side)
    ax.set(xlim=limits, ylim=limits, xticks=[], yticks=[], aspect="equal")


def make_figure(context: ProblemContext, nr_requests: int, path: Path) -> None:
    """Draw one instance per spatial type (columns), with and without streets (rows)."""
    rows = {
        "Without streets": None,
        "Old town": TownStyle.old_town().make_map(seed=5),
    }
    fig, axes = plt.subplots(2, 3, figsize=(11, 8), layout="constrained")
    for row, (name, streets) in zip(axes, rows.items()):
        row[0].set_ylabel(name, fontsize=15)
        for ax, spatial_type in zip(row, TITLES):
            instance = InstanceMaker(seed=11).generate_one(
                ScenarioSize.CUSTOM,
                spatial_type,
                ScenarioArrival.INCREASING,
                ScenarioTiming.LOOSE,
                context=context,
                custom_counts={
                    "max_agents": 30,
                    "requests": nr_requests,
                    "stations": 10,
                    "duplicates": 2,
                },
                streets=streets,
            )
            draw(ax, instance.scenario)
    for ax, title in zip(axes[0], TITLES.values()):
        ax.set_title(title, fontsize=15)
    is_rides = context == ProblemContext.DARP
    names = ["Pickup", "Delivery"] if is_rides else ["Stop"]
    handles = [
        Line2D([], [], linestyle="", label=name, **MARKS[name])
        for name in [*names, "Charging station", "Depot"]
    ]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=len(handles),
        fontsize=13,
        frameon=False,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor="white")
    plt.close(fig)
    print(f"saved {path.name} to {path.parent}/")


if __name__ == "__main__":
    make_figure(ProblemContext.VRPL, 100, OUTDIR / "spatial_families_freight.png")
    make_figure(ProblemContext.DARP, 50, OUTDIR / "spatial_families_rides.png")
