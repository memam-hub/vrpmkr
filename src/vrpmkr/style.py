"""
The look of all plots: colors, markers, and legends.

Every plot takes its colors and markers from here, so that they mean the same in all of
them: shapes stand for what happens at a place, and colors for vehicles.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.lines import Line2D


@dataclass(frozen=True)
class Mark:
    """
    How a kind of place is drawn.

    Attributes:
        label: Name in the legend.
        marker: Marker of matplotlib.
        scale: Size relative to a stop, so that all markers look equally large.
        window_color: Color of its time windows.
    """

    label: str
    marker: str
    scale: float = 1.0
    window_color: str = "#555555"

    def line_style(self, size: float, color: str | None = None) -> dict[str, Any]:
        """
        Settings for Axes.plot that draw markers without a line, in the color of a
        vehicle or, by default, in PLACE_COLOR.
        """
        return {
            "linestyle": "",
            "marker": self.marker,
            "markerfacecolor": color or PLACE_COLOR,
            "markeredgecolor": "white",
            "markeredgewidth": max(0.5, size / 12),
            "markersize": size * self.scale,
        }

    def window_style(self) -> dict[str, Any]:
        """Settings for Axes.plot that draw a time window, with a marker at each end."""
        line = {"color": self.window_color, "linewidth": 4, "linestyle": "-"}
        return self.line_style(14, self.window_color) | line

    def legend_entry(self, size: float = 9.0) -> Line2D:
        """The entry of this kind of place in a legend."""
        return Line2D([], [], label=self.label, **self.line_style(size))


PLACE_COLOR = "#222222"  # of places that belong to no vehicle

DEPOT = Mark("Depot", "s", 1.1)
STATION = Mark("Charging station", "P", 1.4)
STOP = Mark("Stop", "o")
PICKUP = Mark("Pickup", "o")
DELIVERY = Mark("Delivery", "^", 1.2, window_color="#a8a8a8")
PICKUP_AND_DELIVERY = Mark("Pickup and delivery", "D", 0.92)

# one per vehicle, repeated for larger fleets
ROUTE_COLORS = (
    "#c2185b",
    "#6a1b9a",
    "#00838f",
    "#795548",
    "#e0457b",
    "#3f51b5",
    "#827717",
    "#607d8b",
    "#b71c1c",
    "#9575cd",
)

# keys are the values of LandUse
LAND_USE_COLORS = {
    "residential": "#fbf3da",
    "mixed": "#f8d9b5",
    "commercial": "#f3bcbc",
    "industrial": "#d5cbe6",
    "public": "#bcd9ee",
    "open_space": "#c0e0b4",
    "farmland": "#f1f5e6",
}

# color and line width, from background to foreground. Keys are the values of RoadClass.
ROAD_LINES = {
    "lane": ("#c9c5bd", 1.5),
    "street": ("#c9c5bd", 2.0),
    "collector": ("#aca69b", 3.0),
    "country_road": ("#b5afa4", 2.5),
    "arterial": ("#8f897e", 4.0),
    "ramp": ("#d9a441", 2.5),
    "highway": ("#d9a441", 5.0),
}

LEGEND_ROWS = 22  # more entries start another column


def route_color(index: int) -> str:
    """The color of the vehicle with this position in the fleet."""
    return ROUTE_COLORS[index % len(ROUTE_COLORS)]


def stop_mark(load_pickup: float, load_delivery: float) -> Mark:
    """The mark of a freight stop: pickup, delivery, or both."""
    if load_pickup > 0.0 and load_delivery > 0.0:
        return PICKUP_AND_DELIVERY
    return PICKUP if load_pickup > 0.0 else DELIVERY


def add_legend(ax: Axes, handles: Sequence[Artist]) -> None:
    """Add a legend on the right, outside of the plot."""
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0.0,
        ncols=math.ceil(len(handles) / LEGEND_ROWS),
        edgecolor="k",
    )


@contextmanager
def plot_style() -> Iterator[None]:
    """Use the font of all plots while a plot is drawn, and restore it afterwards."""
    with plt.rc_context():
        plt.rc("text", usetex=False)
        plt.rc("font", family="serif", size=24)
        plt.rc("figure.constrained_layout", use=True)  # leaves space for the legend
        yield
