"""
The look of all plots: colors, markers, and legends.

Every plot takes its colors and markers from here, so that a pickup, a depot, or a
route looks the same in all of them.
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
        color: Fill color.
        marker: Marker of matplotlib.
        scale: Size relative to a stop, so that all markers look equally large.
        second_color: Color of the right half, for a place with two purposes.
    """

    label: str
    color: str
    marker: str
    scale: float = 1.0
    second_color: str | None = None

    def line_style(self, size: float) -> dict[str, Any]:
        """Settings for Axes.plot that draw markers without a line."""
        return {
            "linestyle": "",
            "marker": self.marker,
            "fillstyle": "left" if self.second_color else "full",
            "markerfacecolor": self.color,
            "markerfacecoloralt": self.second_color or "none",
            "markeredgecolor": "white",
            "markeredgewidth": max(0.5, size / 12),
            "markersize": size * self.scale,
        }

    def window_style(self) -> dict[str, Any]:
        """Settings for Axes.plot that draw a time window, with a marker at each end."""
        line: dict[str, Any] = {"color": self.color, "linewidth": 4, "linestyle": "-"}
        if self.second_color:  # stripes in both colors
            line |= {"linestyle": (0, (3, 3)), "gapcolor": self.second_color}
        return self.line_style(14) | line

    def legend_entry(self, size: float = 9.0) -> Line2D:
        """The entry of this kind of place in a legend."""
        return Line2D([], [], label=self.label, **self.line_style(size))


DEPOT = Mark("Depot", "#000000", "s", 1.15)
STATION = Mark("Charging station", "#e65100", "P", 1.45)
STOP = Mark("Stop", "#1f5fbf", "o")
PICKUP = Mark("Pickup", "#1f5fbf", "o")
DELIVERY = Mark("Delivery", "#2ca02c", "^", 1.2)
PICKUP_AND_DELIVERY = Mark(
    "Pickup and delivery", PICKUP.color, "o", 1.1, second_color=DELIVERY.color
)

# one per vehicle, repeated for larger fleets. None is the color of a place.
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
