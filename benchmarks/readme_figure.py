"""
Draw the picture at the top of the README: the routes of one instance in each town style.

Run: python benchmarks/readme_figure.py
"""

from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from vrpmkr import (
    InstanceMaker,
    ProblemContext,
    ProblemInstance,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
    TownStyle,
)

OUTFILE = Path(__file__).parent / "output" / "figures" / "towns.png"
ROUTE_COLORS = ("#1f5fbf", "#c2185b", "#00796b", "#6a1b9a", "#5d4037", "#37474f")
MARKS = {
    "Depot": {"marker": "s", "color": "black", "markersize": 9},
    "Charging station": {"marker": "P", "color": "#e65100", "markersize": 10},
    "Stop": {"marker": "o", "color": "#444444", "markersize": 5.5},
}


def draw(ax: Axes, instance: ProblemInstance, title: str) -> None:
    """Draw the map of an instance with the routes and locations on it."""
    scenario = instance.scenario
    town = scenario.network.streets
    assert town is not None
    town.plot(ax)
    edge = {"linestyle": "", "markeredgecolor": "white", "zorder": 6}
    routes = [(name, j.route) for name, j in instance.solution.agent_journeys.items()]
    for (name, route), color in zip(routes, ROUTE_COLORS):
        for first, second in pairwise(route):
            x, y = zip(*scenario.network.path(first, second, name))
            ax.plot(x, y, color=color, linewidth=2.0, zorder=5, solid_capstyle="round")
        stops = [scenario.network.node(n).location for n in route[1:-1]]
        ax.plot(*zip(*stops), **(MARKS["Stop"] | edge | {"color": color}))
    for places, mark in (
        (scenario.stations, "Charging station"),
        (scenario.depots, "Depot"),
    ):
        if places:
            points = [place.location for place in places.values()]
            ax.plot(*zip(*points), **(MARKS[mark] | edge | {"zorder": 7}))
    assert town.area is not None
    left, bottom, right, top = town.area
    ax.set(xlim=(left, right), ylim=(bottom, top), xticks=[], yticks=[], aspect="equal")
    ax.set_title(title, loc="left", fontsize=15)


def main() -> None:
    styles = {
        "Grid city": TownStyle.grid_city(),
        "Old town": TownStyle.old_town(),
        "Small town": TownStyle.small_town(),
    }
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.35), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.12)
    for ax, (title, style) in zip(axes, styles.items()):
        instance = InstanceMaker(seed=1).generate_one(
            ScenarioSize.M,
            ScenarioType.RANDOM,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            context=ProblemContext.VRPL,
            streets=style,
        )
        instance.solution.validate_solution_feasibility()
        size = f"{style.side_m / 1000:.0f} x {style.side_m / 1000:.0f} km"
        draw(ax, instance, f"{title}, {size}")
        print(
            f"{title}: {len(instance.scenario.requests)} requests, "
            f"{len(instance.solution.agent_journeys)} vehicles"
        )
    marks = [Line2D([], [], linestyle="", label=n, **m) for n, m in MARKS.items()]
    route = Line2D([], [], color=ROUTE_COLORS[0], linewidth=2.0, label="Route")
    fig.legend(
        handles=[*marks, route],
        loc="outside lower center",
        ncols=4,
        fontsize=15,
        frameon=False,
    )
    OUTFILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTFILE, dpi=150, facecolor="white")
    print(f"saved {OUTFILE}")


if __name__ == "__main__":
    main()
