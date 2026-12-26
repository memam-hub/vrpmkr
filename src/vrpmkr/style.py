"""
The look of all plots: colors, markers, and legends.

Every plot takes its colors and markers from here, so that a pickup, a depot, or a
route looks the same in all of them.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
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
    """

    label: str
    color: str
    marker: str
    scale: float = 1.0

    def line_style(self, size: float) -> dict[str, Any]:
        """Settings for Axes.plot that draw markers without a line."""
        return {
            "linestyle": "",
            "marker": self.marker,
            "markerfacecolor": self.color,
            "markeredgecolor": "white",
            "markeredgewidth": max(0.5, size / 12),
            "markersize": size * self.scale,
        }

    def legend_entry(self, size: float = 9.0) -> Line2D:
        """The entry of this kind of place in a legend."""
        return Line2D([], [], label=self.label, **self.line_style(size))


DEPOT = Mark("Depot", "#000000", "s", 1.15)
STATION = Mark("Charging station", "#e65100", "P", 1.45)
STOP = Mark("Stop", "#1f5fbf", "o")
PICKUP = Mark("Pickup", "#1f5fbf", "o")
DELIVERY = Mark("Delivery", "#2ca02c", "^", 1.2)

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

LEGEND_BOX = {"framealpha": 0.7, "edgecolor": "k", "facecolor": "w"}


def route_color(index: int) -> str:
    """The color of the vehicle with this position in the fleet."""
    return ROUTE_COLORS[index % len(ROUTE_COLORS)]


@contextmanager
def plot_style() -> Iterator[None]:
    """Use the font of all plots while a plot is drawn, and restore it afterwards."""
    with plt.rc_context():
        plt.rc("text", usetex=False)
        plt.rc("font", family="serif", size=24)
        yield
