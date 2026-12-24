"""
Street maps: road networks, and the fastest routes on them. See street_presets.py for
generating one.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import NamedTuple

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection

from .core import Validator

Point = tuple[float, float]


class RoadClass(StrEnum):
    """
    Kind of road. It sets the average travel speed, which includes stops at crossings.
    """

    LANE = "lane"  # narrow streets of an old center
    STREET = "street"
    ARTERIAL = "arterial"
    COUNTRY_ROAD = "country_road"
    HIGHWAY = "highway"

    @property
    def speed_m_s(self) -> float:
        """Average travel speed in m/s."""
        return _SPEED_KM_H[self] / 3.6

    @property
    def allows_stops(self) -> bool:
        """Whether requests, stations, and depots can be located along the road."""
        return self != RoadClass.HIGHWAY


_SPEED_KM_H: dict[RoadClass, float] = {
    RoadClass.LANE: 12.0,
    RoadClass.STREET: 20.0,
    RoadClass.ARTERIAL: 30.0,
    RoadClass.COUNTRY_ROAD: 40.0,
    RoadClass.HIGHWAY: 60.0,
}


@dataclass(frozen=True)
class Street:
    """
    A straight piece of road between two crossings.

    Attributes:
        start: Index of the first crossing.
        end: Index of the second crossing.
        road: Kind of road.
        one_way: Whether it can only be used from start to end.
    """

    start: int
    end: int
    road: RoadClass
    one_way: bool = False


class StreetPosition(NamedTuple):
    """
    A point on a street.

    Attributes:
        street: Index of the street.
        share: Position along the street, from 0 (its start) to 1 (its end).
    """

    street: int
    share: float


@dataclass(frozen=True)
class StreetRoute:
    """
    The fastest route between two points.

    Attributes:
        points: Coordinates (m) of the origin, the crossings on the way, and the
            destination.
        length_m: Length of the route per kind of road, in meters.
    """

    points: list[Point]
    length_m: dict[RoadClass, float]

    @property
    def distance_m(self) -> float:
        """Total length in meters."""
        return sum(self.length_m.values())

    @property
    def segments(self) -> list[tuple[float, float]]:
        """List of (speed_m_s, time_min), one per kind of road."""
        return [
            (road.speed_m_s, length / road.speed_m_s / 60.0)
            for road, length in self.length_m.items()
        ] or [(0.0, 0.0)]

    @property
    def time_min(self) -> float:
        """Total travel time in minutes."""
        return sum(t for _, t in self.segments)


@dataclass
class StreetMap:
    """
    A road network. Routes between any two points on it are the fastest ones.

    Every crossing can be reached from every other one.

    Attributes:
        crossings: Coordinates of the crossings in meters.
        streets: Streets between the crossings.
    """

    crossings: list[Point]
    streets: list[Street]
    _links: list[list[tuple[int, float, int]]] = field(
        init=False, repr=False, compare=False
    )
    _stop_streets: np.ndarray = field(init=False, repr=False, compare=False)
    _stop_starts: np.ndarray = field(init=False, repr=False, compare=False)
    _stop_vectors: np.ndarray = field(init=False, repr=False, compare=False)
    _length: list[float] = field(init=False, repr=False, compare=False)
    _last_routes: tuple[tuple[Point, ...], list[list[StreetRoute]]] | None = field(
        init=False, repr=False, compare=False, default=None
    )

    def __post_init__(self) -> None:
        Validator.is_non_empty_list("crossings", self.crossings)
        Validator.is_non_empty_list("streets", self.streets)
        self._length = [
            math.dist(self.crossings[s.start], self.crossings[s.end])
            for s in self.streets
        ]
        # crossing -> [(next crossing, travel time in s, street index)]
        self._links = [[] for _ in self.crossings]
        for i, s in enumerate(self.streets):
            seconds = self._length[i] / s.road.speed_m_s
            self._links[s.start].append((s.end, seconds, i))
            if not s.one_way:
                self._links[s.end].append((s.start, seconds, i))
        self._stop_streets = np.array(
            [i for i, s in enumerate(self.streets) if s.road.allows_stops], dtype=int
        )
        if self._stop_streets.size == 0:
            raise ValueError("no street allows stops")
        xy = np.array(self.crossings, dtype=float)
        ends = np.array([(s.start, s.end) for s in self.streets])[self._stop_streets]
        self._stop_starts = xy[ends[:, 0]]
        self._stop_vectors = xy[ends[:, 1]] - self._stop_starts
        if not self._is_strongly_connected():
            raise ValueError("some crossings cannot be reached from others")

    def _is_strongly_connected(self) -> bool:
        """Check that the first crossing reaches, and is reached by, all others."""
        forward: list[list[int]] = [[] for _ in self.crossings]
        backward: list[list[int]] = [[] for _ in self.crossings]
        for i, links in enumerate(self._links):
            for j, _, _ in links:
                forward[i].append(j)
                backward[j].append(i)
        for neighbors in (forward, backward):
            seen = {0}
            stack = [0]
            while stack:
                for j in neighbors[stack.pop()]:
                    if j not in seen:
                        seen.add(j)
                        stack.append(j)
            if len(seen) < len(self.crossings):
                return False
        return True

    # --- places and routes -----------------------------------------------------------

    def locate(self, point: Point) -> StreetPosition:
        """Return the nearest position on a street that allows stops."""
        along = self._stop_vectors
        offset = np.array(point) - self._stop_starts
        share = np.clip((offset * along).sum(1) / (along * along).sum(1), 0.0, 1.0)
        gap = offset - share[:, None] * along
        best = int(np.argmin((gap * gap).sum(1)))
        return StreetPosition(int(self._stop_streets[best]), float(share[best]))

    def coordinates(self, position: StreetPosition) -> Point:
        """Return the coordinates of a position in meters."""
        s = self.streets[position.street]
        (x0, y0), (x1, y1) = self.crossings[s.start], self.crossings[s.end]
        return x0 + position.share * (x1 - x0), y0 + position.share * (y1 - y0)

    def snap(self, point: Point) -> Point:
        """Return the nearest point on a street that allows stops."""
        return self.coordinates(self.locate(point))

    def route(self, origin: Point, destination: Point) -> StreetRoute:
        """
        Return the fastest route between two points, from the nearest point on a street
        to the nearest point on a street.
        """
        return self._routes([origin], [destination])[0][0]

    def routes(self, points: Sequence[Point]) -> list[list[StreetRoute]]:
        """
        Return the fastest routes between all given points: item [i][j] leads from point
        i to point j. The last result is kept, as growing a fleet needs it repeatedly.
        """
        key = tuple(points)
        if self._last_routes is None or self._last_routes[0] != key:
            self._last_routes = key, self._routes(key, key)
        return self._last_routes[1]

    def _routes(
        self, origins: Sequence[Point], destinations: Sequence[Point]
    ) -> list[list[StreetRoute]]:
        """Return the fastest route from each origin to each destination."""
        ends = [self.locate(d) for d in destinations]
        entries = [self._entries(end) for end in ends]
        targets = {i for entry in entries for i, _ in entry}
        routes = []
        for origin in origins:
            beg = self.locate(origin)
            exits = self._exits(beg)
            seconds, previous = self._search(exits, targets)
            routes.append(
                [
                    self._trace(beg, end, entry, exits, seconds, previous)
                    for end, entry in zip(ends, entries, strict=True)
                ]
            )
        return routes

    def longest_trip_min(self) -> float:
        """Travel time (min) of the longest of the fastest routes from the corners."""
        xy = np.array(self.crossings, dtype=float)
        corners = [
            int(np.argmin(np.hypot(xy[:, 0] - x, xy[:, 1] - y)))
            for x in (xy[:, 0].min(), xy[:, 0].max())
            for y in (xy[:, 1].min(), xy[:, 1].max())
        ]
        everywhere = set(range(len(self.crossings)))
        return max(
            max(self._search([(corner, 0.0)], everywhere)[0].values()) / 60.0
            for corner in corners
        )

    def _seconds(self, street: int, share: float) -> float:
        """Travel time (s) along a share of a street."""
        return share * self._length[street] / self.streets[street].road.speed_m_s

    def _exits(self, position: StreetPosition) -> list[tuple[int, float]]:
        """Crossings directly reachable from a position, and the time (s) to them."""
        i, share = position
        s = self.streets[i]
        exits = [(s.end, self._seconds(i, 1.0 - share))]
        if not s.one_way or share < _AT_CROSSING:
            exits.append((s.start, self._seconds(i, share)))
        return exits

    def _entries(self, position: StreetPosition) -> list[tuple[int, float]]:
        """Crossings from which a position is directly reachable, and the time (s)."""
        i, share = position
        s = self.streets[i]
        entries = [(s.start, self._seconds(i, share))]
        if not s.one_way or share > 1.0 - _AT_CROSSING:
            entries.append((s.end, self._seconds(i, 1.0 - share)))
        return entries

    def _search(
        self, exits: list[tuple[int, float]], targets: set[int]
    ) -> tuple[dict[int, float], dict[int, int]]:
        """
        Dijkstra's algorithm, until all targets are reached.

        Args:
            exits: Crossings to start from, and the time (s) at which each is reached.
            targets: Crossings to reach.

        Returns:
            dict[int, float]: Time (s) of the fastest route to each crossing visited.
            dict[int, int]: The last street on this route.
        """
        seconds: dict[int, float] = {}
        previous: dict[int, int] = {}
        missing = set(targets)
        queue = [(t, i, -1) for i, t in exits]
        heapq.heapify(queue)
        while queue and missing:
            t, i, street = heapq.heappop(queue)
            if i in seconds:
                continue
            seconds[i] = t
            missing.discard(i)
            if street >= 0:
                previous[i] = street
            for j, dt, k in self._links[i]:
                if j not in seconds:
                    heapq.heappush(queue, (t + dt, j, k))
        return seconds, previous

    def _trace(
        self,
        beg: StreetPosition,
        end: StreetPosition,
        entries: list[tuple[int, float]],
        exits: list[tuple[int, float]],
        seconds: dict[int, float],
        previous: dict[int, int],
    ) -> StreetRoute:
        """Build the route to a position from the result of a search."""
        first, last = self.coordinates(beg), self.coordinates(end)
        last_crossing, dt = min(entries, key=lambda e: seconds[e[0]] + e[1])
        ahead = end.share - beg.share
        if beg.street == end.street:
            s = self.streets[beg.street]
            direct = self._seconds(beg.street, abs(ahead))
            if (ahead >= 0.0 or not s.one_way) and direct <= seconds[
                last_crossing
            ] + dt:
                length = abs(ahead) * self._length[beg.street]
                return StreetRoute(
                    [first, last], {s.road: length} if length > 0.0 else {}
                )
        length_m: dict[RoadClass, float] = {}

        def add(street: int, time_s: float) -> None:
            road = self.streets[street].road
            if time_s > 0.0:
                length_m[road] = length_m.get(road, 0.0) + time_s * road.speed_m_s

        add(end.street, dt)
        crossings = [last_crossing]
        while (street := previous.get(crossings[-1])) is not None:
            add(street, self._seconds(street, 1.0))
            s = self.streets[street]
            crossings.append(s.start if s.end == crossings[-1] else s.end)
        add(beg.street, dict(exits)[crossings[-1]])
        points = [first, *(self.crossings[i] for i in reversed(crossings)), last]
        return StreetRoute(points, length_m)

    # --- plotting and serialization --------------------------------------------------

    def plot(self, ax: Axes) -> None:
        """Draw the streets, with faster roads wider and darker."""
        for road, (color, width) in _LINE_STYLE.items():
            lines = [
                (self.crossings[s.start], self.crossings[s.end])
                for s in self.streets
                if s.road == road
            ]
            ax.add_collection(
                LineCollection(
                    lines, colors=color, linewidths=width, capstyle="round", zorder=0
                )
            )
        ax.autoscale_view()
        ax.set_aspect("equal")

    @classmethod
    def from_dict(cls, data: dict) -> StreetMap:
        """Create a street map from its serialized form."""
        return cls(
            crossings=[(float(x), float(y)) for x, y in data["crossings"]],
            streets=[
                Street(int(i), int(j), RoadClass(road), bool(one_way))
                for i, j, road, one_way in data["streets"]
            ],
        )

    def to_dict(self) -> dict:
        """Return a JSON-serializable form."""
        return {
            "crossings": [list(c) for c in self.crossings],
            "streets": [[s.start, s.end, s.road, s.one_way] for s in self.streets],
        }


# a stop this close to a crossing (as a share of the street) can turn in any direction
_AT_CROSSING = 1.0e-9

# color and line width per kind of road, from background to foreground
_LINE_STYLE: dict[RoadClass, tuple[str, float]] = {
    RoadClass.LANE: ("#c9c5bd", 0.8),
    RoadClass.STREET: ("#c9c5bd", 1.0),
    RoadClass.COUNTRY_ROAD: ("#b5afa4", 1.3),
    RoadClass.ARTERIAL: ("#8f897e", 2.2),
    RoadClass.HIGHWAY: ("#d9a441", 3.0),
}
