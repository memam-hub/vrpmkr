"""
Street maps: road networks, and the fastest routes of a vehicle on them.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import NamedTuple

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection

from .core import Validator

Point = tuple[float, float]

# A stop this close (m) to a crossing can leave in, or be reached from, any direction.
_AT_CROSSING_M = 0.01
# Routes are compared by their time in whole microseconds. Equally fast routes are then
# really equal, and the order of the streets decides instead of rounding errors.
_MICROSECONDS = 1.0e6


class RoadClass(StrEnum):
    """Kind of road."""

    LANE = "lane"  # narrow streets of an old center
    STREET = "street"
    ARTERIAL = "arterial"
    COUNTRY_ROAD = "country_road"
    HIGHWAY = "highway"

    @property
    def allows_stops(self) -> bool:
        """Whether requests, stations, and depots can be located along the road."""
        return self != RoadClass.HIGHWAY


# color and line width per kind of road, from background to foreground
_LINE_STYLE: dict[RoadClass, tuple[str, float]] = {
    RoadClass.LANE: ("#c9c5bd", 1.5),
    RoadClass.STREET: ("#c9c5bd", 2.0),
    RoadClass.COUNTRY_ROAD: ("#b5afa4", 2.5),
    RoadClass.ARTERIAL: ("#8f897e", 4.0),
    RoadClass.HIGHWAY: ("#d9a441", 5.0),
}


@dataclass(frozen=True)
class Street:
    """
    A straight piece of road between two crossings.

    Attributes:
        start: Index of the first crossing.
        end: Index of the second crossing.
        speed_limit_km_h: Vehicles drive at this speed, unless their own top speed is
            lower (see BaseAgent.max_speed_km_h).
        road: Kind of road.
        one_way: Whether it can only be used from start to end.
    """

    start: int
    end: int
    speed_limit_km_h: float
    road: RoadClass = RoadClass.STREET
    one_way: bool = False

    def __post_init__(self) -> None:
        Validator.is_positive("speed_limit_km_h", self.speed_limit_km_h)
        if self.start == self.end:
            raise ValueError("a street must connect two different crossings")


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
    The fastest route of a vehicle between two points.

    Attributes:
        points: Coordinates (m) of the origin, the crossings on the way, and the
            destination.
        length_by_speed: Length (m) driven at each speed (m/s).
    """

    points: list[Point]
    length_by_speed: dict[float, float]

    @property
    def distance_m(self) -> float:
        """Total length in meters."""
        return sum(self.length_by_speed.values())

    @property
    def segments(self) -> list[tuple[float, float]]:
        """List of (speed_m_s, time_min), like DrivingCycle.segments_from_dist."""
        return [
            (speed, length / speed / 60.0)
            for speed, length in sorted(self.length_by_speed.items())
        ] or [(0.0, 0.0)]


@dataclass
class StreetMap:
    """
    A road network. Every crossing must be reachable from every other one.

    Attributes:
        crossings: Coordinates of the crossings in meters.
        streets: Streets between the crossings.
    """

    crossings: list[Point]
    streets: list[Street]
    _length: list[float] = field(init=False, repr=False, compare=False)
    _next: list[list[tuple[int, int]]] = field(init=False, repr=False, compare=False)
    _before: list[list[tuple[int, int]]] = field(init=False, repr=False, compare=False)
    _stop_streets: np.ndarray = field(init=False, repr=False, compare=False)
    _stop_starts: np.ndarray = field(init=False, repr=False, compare=False)
    _stop_vectors: np.ndarray = field(init=False, repr=False, compare=False)
    _costs: dict[float | None, list[int]] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )
    _routes: dict[float | None, list[list[StreetRoute]]] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )
    _routed_points: tuple[Point, ...] = field(
        init=False, repr=False, compare=False, default=()
    )

    def __post_init__(self) -> None:
        Validator.is_non_empty_list("crossings", self.crossings)
        Validator.is_non_empty_list("streets", self.streets)
        nr = len(self.crossings)
        if not all(0 <= i < nr for s in self.streets for i in (s.start, s.end)):
            raise ValueError("a street starts or ends at an unknown crossing")
        self._length = [
            math.dist(self.crossings[s.start], self.crossings[s.end])
            for s in self.streets
        ]
        if not (all(map(math.isfinite, self._length)) and min(self._length) > 0.0):
            raise ValueError("every street must have a finite, positive length")
        # crossing -> [(neighbor, street)] in, and against, the direction of travel
        self._next = [[] for _ in self.crossings]
        self._before = [[] for _ in self.crossings]
        for i, s in enumerate(self.streets):
            for a, b in [(s.start, s.end)] + [(s.end, s.start)] * (not s.one_way):
                self._next[a].append((b, i))
                self._before[b].append((a, i))
        self._stop_streets = np.array(
            [i for i, s in enumerate(self.streets) if s.road.allows_stops], dtype=int
        )
        if self._stop_streets.size == 0:
            raise ValueError("no street allows stops")
        xy = np.array(self.crossings, dtype=float)
        ends = np.array([(s.start, s.end) for s in self.streets])[self._stop_streets]
        self._stop_starts = xy[ends[:, 0]]
        self._stop_vectors = xy[ends[:, 1]] - self._stop_starts
        for backward in (False, True):
            if len(self._search([(0, 0)], None, None, backward)[0]) < nr:
                raise ValueError("some crossings cannot be reached from others")

    # --- places ----------------------------------------------------------------------

    @property
    def side_m(self) -> float:
        """Length (m) of the longer side of the map."""
        xy = np.array(self.crossings, dtype=float)
        return float((xy.max(0) - xy.min(0)).max())

    def locate(self, point: Point) -> StreetPosition:
        """Return the nearest position on a street that allows stops."""
        along = self._stop_vectors
        offset = np.array(point) - self._stop_starts
        share = np.clip((offset * along).sum(1) / (along * along).sum(1), 0.0, 1.0)
        gap = np.hypot(*(offset - share[:, None] * along).T)
        best = int(np.argmin(np.round(gap, 3)))  # the first one if equally close
        return StreetPosition(int(self._stop_streets[best]), float(share[best]))

    def coordinates(self, position: StreetPosition) -> Point:
        """Return the coordinates of a position in meters."""
        s = self.streets[position.street]
        (x0, y0), (x1, y1) = self.crossings[s.start], self.crossings[s.end]
        return x0 + position.share * (x1 - x0), y0 + position.share * (y1 - y0)

    def snap(self, point: Point) -> Point:
        """Return the nearest point on a street that allows stops."""
        return self.coordinates(self.locate(point))

    def point_at(self, share: float) -> Point:
        """
        Return a point by its share (0 to 1) of the total length of all streets that
        allow stops. A uniformly random share gives a uniformly random place.
        """
        rest = share * sum(self._length[i] for i in self._stop_streets)
        for i in self._stop_streets:
            if rest <= self._length[i]:
                break
            rest -= self._length[i]
        return self.coordinates(
            StreetPosition(int(i), min(1.0, rest / self._length[i]))
        )

    # --- routes ----------------------------------------------------------------------

    def top_speed(self, max_speed_km_h: float | None) -> float | None:
        """
        Return the top speed (km/h) of a vehicle as far as it matters on this map: None
        if it can drive at all speed limits. Vehicles with the same value take the same
        routes.
        """
        fastest = max(s.speed_limit_km_h for s in self.streets)
        if max_speed_km_h is None or max_speed_km_h >= fastest:
            return None
        return max_speed_km_h

    def route(
        self, origin: Point, destination: Point, max_speed_km_h: float | None = None
    ) -> StreetRoute:
        """
        Return the fastest route between two points, each moved to the nearest street
        that allows stops.

        Args:
            origin: Coordinates (m) of the origin.
            destination: Coordinates (m) of the destination.
            max_speed_km_h: Optional. Top speed of the vehicle.
        """
        top_speed = self.top_speed(max_speed_km_h)
        return self._find_routes([origin], [destination], top_speed)[0][0]

    def routes(
        self, points: Sequence[Point], max_speed_km_h: float | None = None
    ) -> list[list[StreetRoute]]:
        """
        Return the fastest routes between all given points: item [i][j] leads from point
        i to point j. The results for the last points are kept, as they are needed again
        for every fleet size that the generator tries.
        """
        key = tuple(points)
        if key != self._routed_points:
            self._routed_points = key
            self._routes.clear()
        top_speed = self.top_speed(max_speed_km_h)
        if top_speed not in self._routes:
            self._routes[top_speed] = self._find_routes(key, key, top_speed)
        return self._routes[top_speed]

    def longest_trips_min(
        self, places: Iterable[Point], max_speed_km_h: float | None = None
    ) -> tuple[float, float]:
        """
        Return upper limits for the travel time (min) from any of the places to any
        stop, and from any stop to any of the places.
        """
        top_speed = self.top_speed(max_speed_km_h)
        cost = self._street_costs(top_speed)
        away = back = 0
        for place in map(self.locate, places):
            reached, _ = self._search(self._exits(place, top_speed), None, top_speed)
            left, _ = self._search(
                self._entries(place, top_speed), None, top_speed, backward=True
            )
            for i in self._stop_streets:
                s = self.streets[i]
                away = max(away, reached[s.start] + cost[i])
                back = max(back, cost[i] + left[s.end])
        return away / _MICROSECONDS / 60.0, back / _MICROSECONDS / 60.0

    def _speed_m_s(self, street: int, top_speed: float | None) -> float:
        """Speed of a vehicle on a street."""
        limit = self.streets[street].speed_limit_km_h
        return (limit if top_speed is None else min(limit, top_speed)) / 3.6

    def _street_costs(self, top_speed: float | None) -> list[int]:
        """Travel time along each street, in microseconds."""
        if top_speed not in self._costs:
            self._costs[top_speed] = [
                round(length / self._speed_m_s(i, top_speed) * _MICROSECONDS)
                for i, length in enumerate(self._length)
            ]
        return self._costs[top_speed]

    def _exits(
        self, position: StreetPosition, top_speed: float | None
    ) -> list[tuple[int, int]]:
        """Crossings directly reachable from a position, and the time to them."""
        i, share = position
        s, cost = self.streets[i], self._street_costs(top_speed)[i]
        exits = [(s.end, round((1.0 - share) * cost))]
        if not s.one_way or share * self._length[i] <= _AT_CROSSING_M:
            exits.append((s.start, round(share * cost)))
        return exits

    def _entries(
        self, position: StreetPosition, top_speed: float | None
    ) -> list[tuple[int, int]]:
        """Crossings from which a position is directly reachable, and the time."""
        i, share = position
        s, cost = self.streets[i], self._street_costs(top_speed)[i]
        entries = [(s.start, round(share * cost))]
        if not s.one_way or (1.0 - share) * self._length[i] <= _AT_CROSSING_M:
            entries.append((s.end, round((1.0 - share) * cost)))
        return entries

    def _find_routes(
        self,
        origins: Sequence[Point],
        destinations: Sequence[Point],
        top_speed: float | None,
    ) -> list[list[StreetRoute]]:
        """Return the fastest route from each origin to each destination."""
        ends = [self.locate(d) for d in destinations]
        entries = [self._entries(end, top_speed) for end in ends]
        targets = {i for entry in entries for i, _ in entry}
        routes = []
        for beg in map(self.locate, origins):
            exits = self._exits(beg, top_speed)
            cost, previous = self._search(exits, targets, top_speed)
            routes.append(
                [
                    self._trace(beg, end, entry, cost, previous, top_speed)
                    for end, entry in zip(ends, entries, strict=True)
                ]
            )
        return routes

    def _search(
        self,
        starts: list[tuple[int, int]],
        targets: set[int] | None,
        top_speed: float | None,
        backward: bool = False,
    ) -> tuple[dict[int, int], dict[int, int]]:
        """
        Dijkstra's algorithm, until all targets are reached.

        Args:
            starts: Crossings to start from, and the time at which each is reached.
            targets: Crossings to reach. None = all.
            top_speed: Top speed of the vehicle, see top_speed().
            backward: Whether to search against the direction of travel, i.e., for the
                times from everywhere to the starts.

        Returns:
            dict[int, int]: Time of the fastest route to each crossing visited.
            dict[int, int]: The last street on this route.
        """
        street_costs = self._street_costs(top_speed)
        neighbors = self._before if backward else self._next
        cost: dict[int, int] = {}
        previous: dict[int, int] = {}
        missing = set(range(len(self.crossings)) if targets is None else targets)
        queue = [(c, i, -1) for i, c in starts]
        heapq.heapify(queue)
        while queue and missing:
            c, i, street = heapq.heappop(queue)
            if i in cost:
                continue
            cost[i] = c
            missing.discard(i)
            if street >= 0:
                previous[i] = street
            for j, k in neighbors[i]:
                if j not in cost:
                    heapq.heappush(queue, (c + street_costs[k], j, k))
        return cost, previous

    def _trace(
        self,
        beg: StreetPosition,
        end: StreetPosition,
        entries: list[tuple[int, int]],
        cost: dict[int, int],
        previous: dict[int, int],
        top_speed: float | None,
    ) -> StreetRoute:
        """Build the route to a position from the result of a search."""
        length_by_speed: dict[float, float] = {}

        def _drive(street: int, share: float) -> None:
            length = share * self._length[street]
            if length > 0.0:
                speed = self._speed_m_s(street, top_speed)
                length_by_speed[speed] = length_by_speed.get(speed, 0.0) + length

        first, last = self.coordinates(beg), self.coordinates(end)
        crossing, rest = min(entries, key=lambda e: cost[e[0]] + e[1])
        if beg.street == end.street:
            s = self.streets[beg.street]
            ahead = end.share - beg.share
            direct = round(abs(ahead) * self._street_costs(top_speed)[beg.street])
            allowed = (
                not s.one_way or ahead * self._length[beg.street] >= -_AT_CROSSING_M
            )
            if allowed and direct <= cost[crossing] + rest:
                _drive(beg.street, abs(ahead))
                return StreetRoute(_distinct([first, last]), length_by_speed)
        end_street = self.streets[end.street]
        _drive(
            end.street, end.share if crossing == end_street.start else 1.0 - end.share
        )
        crossings = [crossing]
        while (street := previous.get(crossings[-1])) is not None:
            _drive(street, 1.0)
            s = self.streets[street]
            crossings.append(s.start if s.end == crossings[-1] else s.end)
        beg_street = self.streets[beg.street]
        _drive(
            beg.street,
            beg.share if crossings[-1] == beg_street.start else 1.0 - beg.share,
        )
        points = [first, *(self.crossings[i] for i in reversed(crossings)), last]
        return StreetRoute(_distinct(points), length_by_speed)

    # --- plotting and serialization --------------------------------------------------

    def plot(self, ax: Axes) -> None:
        """Draw the streets behind everything else, faster roads wider and darker."""
        for road, (color, width) in _LINE_STYLE.items():
            lines = [
                (self.crossings[s.start], self.crossings[s.end])
                for s in self.streets
                if s.road == road
            ]
            ax.add_collection(
                LineCollection(
                    lines, colors=color, linewidths=width, capstyle="round", zorder=-2
                )
            )

    @classmethod
    def from_dict(cls, data: dict) -> StreetMap:
        """Create a street map from its serialized form."""
        return cls(
            crossings=[(float(x), float(y)) for x, y in data["crossings"]],
            streets=[
                Street(int(start), int(end), float(limit), RoadClass(road), one_way)
                for start, end, limit, road, one_way in data["streets"]
            ],
        )

    def to_dict(self) -> dict:
        """Return a JSON-serializable form."""
        return {
            "crossings": [list(c) for c in self.crossings],
            "streets": [
                [s.start, s.end, s.speed_limit_km_h, str(s.road), s.one_way]
                for s in self.streets
            ],
        }


def _distinct(points: list[Point]) -> list[Point]:
    """Drop points that repeat the one before, e.g., a stop right at a crossing."""
    kept = points[:1]
    for point in points[1:]:
        if math.dist(kept[-1], point) > _AT_CROSSING_M:
            kept.append(point)
    return kept
