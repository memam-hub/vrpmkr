"""
Street maps: road networks, and the fastest routes of a vehicle on them.
"""

from __future__ import annotations

import heapq
import itertools
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PolyCollection

from .core import Validator
from .driving_cycles import DrivingProfile, combine
from .recipe import checksum_of

Point = tuple[float, float]
# crossing -> [(neighbor, travel time in microseconds, street)]
_Links = list[list[tuple[int, int, int]]]

# A stop this close (m) to a crossing can leave in, or be reached from, any direction.
_AT_CROSSING_M = 0.01
# Routes are compared by their time in whole microseconds. Equally fast routes are then
# really equal, and the order of the streets decides instead of rounding errors.
_MICROSECONDS = 1.0e6


class RoadClass(StrEnum):
    """Kind of road."""

    LANE = "lane"  # narrow streets of an old center
    STREET = "street"
    COLLECTOR = "collector"  # leads from side streets to a main road
    ARTERIAL = "arterial"
    COUNTRY_ROAD = "country_road"
    HIGHWAY = "highway"
    RAMP = "ramp"  # leads to or from a highway

    @property
    def allows_stops(self) -> bool:
        """Whether requests, stations, and depots can be located along the road."""
        return self not in (RoadClass.HIGHWAY, RoadClass.RAMP)

    @property
    def cycle_phase(self) -> int:
        """Phase of a driving cycle in dense traffic: low, medium, high, extra high."""
        return {
            RoadClass.LANE: 0,
            RoadClass.STREET: 0,
            RoadClass.COLLECTOR: 0,
            RoadClass.ARTERIAL: 1,
            RoadClass.COUNTRY_ROAD: 2,
            RoadClass.HIGHWAY: 3,
            RoadClass.RAMP: 1,
        }[self]


class LandUse(StrEnum):
    """What the land along a street is used for."""

    RESIDENTIAL = "residential"
    MIXED = "mixed"  # homes above shops
    COMMERCIAL = "commercial"  # shops and offices
    INDUSTRIAL = "industrial"
    PUBLIC = "public"  # schools, hospitals, and the like
    OPEN_SPACE = "open_space"  # parks
    FARMLAND = "farmland"


_LAND_USE_COLORS: dict[LandUse, str] = {
    LandUse.RESIDENTIAL: "#fbf3da",
    LandUse.MIXED: "#f8d9b5",
    LandUse.COMMERCIAL: "#f3bcbc",
    LandUse.INDUSTRIAL: "#d5cbe6",
    LandUse.PUBLIC: "#bcd9ee",
    LandUse.OPEN_SPACE: "#c0e0b4",
    LandUse.FARMLAND: "#f1f5e6",
}

# color and line width per kind of road, from background to foreground
_LINE_STYLE: dict[RoadClass, tuple[str, float]] = {
    RoadClass.LANE: ("#c9c5bd", 1.5),
    RoadClass.STREET: ("#c9c5bd", 2.0),
    RoadClass.COLLECTOR: ("#aca69b", 3.0),
    RoadClass.COUNTRY_ROAD: ("#b5afa4", 2.5),
    RoadClass.ARTERIAL: ("#8f897e", 4.0),
    RoadClass.RAMP: ("#d9a441", 2.5),
    RoadClass.HIGHWAY: ("#d9a441", 5.0),
}


@dataclass(frozen=True)
class Street:
    """
    A piece of road between two crossings.

    Attributes:
        start: Index of the first crossing.
        end: Index of the second crossing.
        speed_limit_km_h: Speed limit. Vehicles drive slower most of the time, see
            DrivingCycle.
        road: Kind of road. Selects the phase of the driving cycle.
        one_way: Whether it can only be used from start to end.
        demand: Number of requests per meter, relative to other streets.
        bends: Coordinates (m) of the bends on the way. Empty for a straight street.
        left: Land use on the left side, seen from start to end. None = unknown.
        right: Land use on the right side.
    """

    start: int
    end: int
    speed_limit_km_h: float
    road: RoadClass = RoadClass.STREET
    one_way: bool = False
    demand: float = 1.0
    bends: tuple[Point, ...] = ()
    left: LandUse | None = None
    right: LandUse | None = None

    def __post_init__(self) -> None:
        Validator.is_positive("speed_limit_km_h", self.speed_limit_km_h)
        Validator.is_non_negative("demand", self.demand)
        if self.start == self.end:
            raise ValueError("a street must connect two different crossings")


class Block(NamedTuple):
    """
    A piece of land enclosed by streets.

    Attributes:
        outline: Corners (m), counterclockwise.
        sides: Streets around it, each with whether the block is on its left side.
        land_use: The most common land use along these streets. None = unknown.
    """

    outline: list[Point]
    sides: list[tuple[int, bool]]
    land_use: LandUse | None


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
        length_by_road: Length (m) by phase of the driving cycle and speed limit (km/h).
        profile: How the vehicle drives.
        find_points: Returns the points of the route.
    """

    length_by_road: dict[tuple[int, float], float]
    profile: DrivingProfile
    find_points: Callable[[], list[Point]] = field(repr=False, compare=False)

    @cached_property
    def points(self) -> list[Point]:
        """
        Coordinates (m) of the origin, all crossings and bends on the way, and the
        destination. Computed when first needed.
        """
        return self.find_points()

    @cached_property
    def distance_m(self) -> float:
        """Total length in meters."""
        return sum(self.length_by_road.values())

    @property
    def segments(self) -> list[tuple[float, float]]:
        """The time (min) spent at each speed (m/s)."""
        return combine(
            (self.profile.pace(*road), length)
            for road, length in self.length_by_road.items()
        )

    @cached_property
    def time_min(self) -> float:
        """Total time in minutes."""
        return sum(
            length * sum(t for _, t in self.profile.pace(*road))
            for road, length in self.length_by_road.items()
        )


class RouteTable(NamedTuple):
    """
    The fastest routes from each of several points to each other one.

    Attributes:
        distances_m: Length of the route from point i to point j (m), as item [i, j].
        times_min: Travel time from point i to point j (min), as item [i, j].
        route: Returns the route itself for the indices i and j.
    """

    distances_m: np.ndarray
    times_min: np.ndarray
    route: Callable[[int, int], StreetRoute]


@dataclass
class StreetMap:
    """
    A road network. Every crossing must be reachable from every other one.

    Attributes:
        crossings: Coordinates of the crossings in meters.
        streets: Streets between the crossings.
        origin: Settings from which the map was generated, see TownStyle.make_map. None
            for other maps.
        area: Left, lower, right, and upper edge of the map (m). By default, the outermost
            crossings.
    """

    crossings: list[Point]
    streets: list[Street]
    origin: dict[str, Any] | None = field(default=None, repr=False, compare=False)
    area: tuple[float, float, float, float] | None = None
    _length: list[float] = field(init=False, repr=False, compare=False)
    _next: list[list[tuple[int, int]]] = field(init=False, repr=False, compare=False)
    _before: list[list[tuple[int, int]]] = field(init=False, repr=False, compare=False)
    # straight pieces of the streets that allow stops
    _piece_street: np.ndarray = field(init=False, repr=False, compare=False)
    _piece_offset: np.ndarray = field(init=False, repr=False, compare=False)
    _piece_start: np.ndarray = field(init=False, repr=False, compare=False)
    _piece_vector: np.ndarray = field(init=False, repr=False, compare=False)
    _costs: dict[DrivingProfile, list[int]] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )
    _links: dict[DrivingProfile, tuple[_Links, _Links]] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )
    _routes: dict[DrivingProfile, RouteTable] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )
    _located: dict[Point, StreetPosition] = field(
        init=False, repr=False, compare=False, default_factory=dict
    )
    _routed_points: tuple[Point, ...] = field(
        init=False, repr=False, compare=False, default=()
    )

    def __post_init__(self) -> None:
        Validator.is_non_empty_list("crossings", self.crossings)
        Validator.is_non_empty_list("streets", self.streets)
        nr = len(self.crossings)
        x, y = zip(*self.crossings, strict=True)
        if self.area is None:
            self.area = min(x), min(y), max(x), max(y)
        left, lower, right, upper = self.area
        if not (
            left <= min(x) and lower <= min(y) and max(x) <= right and max(y) <= upper
        ):
            raise ValueError("area must contain all crossings")
        if not all(0 <= i < nr for s in self.streets for i in (s.start, s.end)):
            raise ValueError("a street starts or ends at an unknown crossing")
        self._length = [
            sum(itertools.starmap(math.dist, itertools.pairwise(self.line(i))))
            for i in range(len(self.streets))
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
        pieces = []
        for i, s in enumerate(self.streets):
            if s.road.allows_stops:
                offset = 0.0
                for p, q in itertools.pairwise(self.line(i)):
                    if p != q:
                        pieces.append((i, offset, *p, q[0] - p[0], q[1] - p[1]))
                        offset += math.dist(p, q)
        if not pieces:
            raise ValueError("no street allows stops")
        table = np.array(pieces, dtype=float)
        self._piece_street = table[:, 0].astype(int)
        self._piece_offset = table[:, 1]
        self._piece_start, self._piece_vector = table[:, 2:4], table[:, 4:6]
        for neighbors in (self._next, self._before):
            links = [[(j, 0, k) for j, k in near] for near in neighbors]
            cost, _ = self._search([(0, 0)], None, links)
            if min(cost) < 0:
                raise ValueError("some crossings cannot be reached from others")

    # --- places ----------------------------------------------------------------------

    @property
    def side_m(self) -> float:
        """Length (m) of the longer side of the map."""
        assert self.area is not None  # see __post_init__
        left, lower, right, upper = self.area
        return max(right - left, upper - lower)

    def line(self, street: int) -> list[Point]:
        """Return the points of a street from its start to its end."""
        s = self.streets[street]
        return [self.crossings[s.start], *s.bends, self.crossings[s.end]]

    def locate(self, point: Point) -> StreetPosition:
        """Return the nearest position on a street that allows stops."""
        if point not in self._located:  # the same stops are needed again and again
            self._located[point] = self._find_position(point)
        return self._located[point]

    def _find_position(self, point: Point) -> StreetPosition:
        """Compare all streets, see locate."""
        along = self._piece_vector
        offset = np.array(point) - self._piece_start
        share = np.clip((offset * along).sum(1) / (along * along).sum(1), 0.0, 1.0)
        gap = np.hypot(*(offset - share[:, None] * along).T)
        best = int(np.argmin(np.round(gap, 3)))  # the first one if equally close
        street = int(self._piece_street[best])
        meters = float(self._piece_offset[best]) + share[best] * math.hypot(
            *along[best]
        )
        return StreetPosition(street, min(1.0, float(meters) / self._length[street]))

    def coordinates(self, position: StreetPosition) -> Point:
        """Return the coordinates of a position in meters."""
        return self._part(position.street, position.share, position.share)[0]

    def _part(self, street: int, first: float, last: float) -> list[Point]:
        """Return the points of a street between two positions (0 to 1) along it."""
        begin, end = sorted((first * self._length[street], last * self._length[street]))
        points: list[Point] = []
        passed = 0.0
        line = self.line(street)
        for i, (a, b) in enumerate(itertools.pairwise(line)):
            length = math.dist(a, b)
            is_last = i == len(line) - 2
            for at in (begin, end):
                if passed <= at < passed + length or (
                    is_last and at >= passed + length
                ):
                    t = min(1.0, (at - passed) / length) if length > 0.0 else 0.0
                    points.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            if begin < passed + length < end and not is_last:
                points.append(b)
            passed += length
        return points if first <= last else points[::-1]

    def snap(self, point: Point) -> Point:
        """Return the nearest point on a street that allows stops."""
        return self.coordinates(self.locate(point))

    @cached_property
    def middles(self) -> np.ndarray:
        """Coordinates (m) halfway along each street."""
        half = [
            self.coordinates(StreetPosition(i, 0.5)) for i in range(len(self.streets))
        ]
        return np.array(half)

    @cached_property
    def lengths(self) -> np.ndarray:
        """Length (m) of each street."""
        return np.array(self._length)

    @cached_property
    def demand(self) -> np.ndarray:
        """Relative number of requests on each street; 0 where stops are not allowed."""
        return np.array(
            [
                length * s.demand if s.road.allows_stops else 0.0
                for length, s in zip(self._length, self.streets, strict=True)
            ]
        )

    @cached_property
    def has_land_uses(self) -> bool:
        """Whether the land use along any street is known."""
        return any(s.left or s.right for s in self.streets)

    def land_use_weights(self, weights: Mapping[LandUse, float]) -> np.ndarray:
        """
        Return the weight of each street, from the weights of the land uses on its sides:
        their mean, with 0 for a land use without a weight. 1 for all streets of a map
        without land uses.
        """
        if not self.has_land_uses:
            return np.ones(len(self.streets))
        return np.array(
            [
                sum(weights.get(use, 0.0) for use in (s.left, s.right) if use) / 2
                for s in self.streets
            ]
        )

    def highway_accesses(self, away_m: float) -> list[Point]:
        """
        Return the places at a distance from the junctions of highways, or less where a
        street is shorter, on the other roads that lead there.
        """
        on_highway = {
            node
            for s in self.streets
            if not s.road.allows_stops
            for node in (s.start, s.end)
        }
        places = []
        for i, s in enumerate(self.streets):
            if s.road.allows_stops:
                share = min(0.5, away_m / self._length[i])
                for node, at in ((s.start, share), (s.end, 1.0 - share)):
                    if node in on_highway:
                        places.append(self.coordinates(StreetPosition(i, at)))
        return places

    def blocks(self) -> list[Block]:
        """Return the pieces of land between the streets, see find_blocks."""
        assert self.area is not None  # see __post_init__
        return find_blocks(self.crossings, self.streets, self.area)

    def sampler(self, weights: np.ndarray) -> Callable[[float], Point]:
        """
        Return a function that turns uniformly random numbers (0 to 1) into random
        places on the streets.

        Args:
            weights: Relative number of places on each street, e.g., demand.
        """
        total = np.cumsum(weights)
        if not total[-1] > 0.0:
            raise ValueError("no street has a positive weight")

        def _place(share: float) -> Point:
            at = share * float(total[-1])
            i = min(int(np.searchsorted(total, at, side="right")), len(total) - 1)
            while weights[i] <= 0.0:  # share = 1 with streets without weight at the end
                i -= 1
            rest = at - float(total[i] - weights[i])
            along = min(1.0, max(0.0, rest / float(weights[i])))
            return self.coordinates(StreetPosition(i, along))

        return _place

    # --- routes ----------------------------------------------------------------------

    def effective_profile(self, profile: DrivingProfile) -> DrivingProfile:
        """
        Return the profile without a top speed that has no effect on this map. Vehicles
        with equal effective profiles take the same routes.
        """
        return profile.simplified(self._roads)

    @cached_property
    def _roads(self) -> set[tuple[int, float]]:
        """Phase of the driving cycle and speed limit of all streets, see _road."""
        return {self._road(i) for i in range(len(self.streets))}

    def route(
        self, origin: Point, destination: Point, profile: DrivingProfile
    ) -> StreetRoute:
        """
        Return the fastest route between two points, each moved to the nearest street
        that allows stops.

        Args:
            origin: Coordinates (m) of the origin.
            destination: Coordinates (m) of the destination.
            profile: How the vehicle drives.
        """
        beg, end = self.locate(origin), self.locate(destination)
        entries = self._entries(end, self._street_costs(profile))
        cost, previous = self._search(
            self._exits(beg, self._street_costs(profile)),
            {i for i, _ in entries},
            self._links_of(profile)[0],
        )
        crossing, rest = min(entries, key=lambda e: cost[e[0]] + e[1])
        if self._is_direct(beg, end, cost[crossing] + rest, profile):
            return self._direct_route(beg, end, profile)
        return self._trace(beg, end, crossing, previous, profile)

    def routes(self, points: Sequence[Point], profile: DrivingProfile) -> RouteTable:
        """
        Return the fastest routes between all given points. The results for the last
        points are kept, as they are needed again for every fleet size that the generator
        tries.
        """
        key = tuple(points)
        if key != self._routed_points:
            self._routed_points = key
            self._routes.clear()
        profile = self.effective_profile(profile)
        if profile not in self._routes:
            self._routes[profile] = self._find_routes(key, profile)
        return self._routes[profile]

    def longest_trips_min(
        self, places: Iterable[Point], profile: DrivingProfile
    ) -> tuple[float, float]:
        """
        Return upper limits for the travel time (min) from any of the places to any
        stop, and from any stop to any of the places.
        """
        cost = self._street_costs(profile)
        onward, backward = self._links_of(profile)
        away = back = 0
        for place in map(self.locate, places):
            reached, _ = self._search(self._exits(place, cost), None, onward)
            left, _ = self._search(self._entries(place, cost), None, backward)
            for i, s in enumerate(self.streets):
                if not s.road.allows_stops:
                    continue
                away = max(away, reached[s.start] + cost[i])
                back = max(back, cost[i] + left[s.end])
        return away / _MICROSECONDS / 60.0, back / _MICROSECONDS / 60.0

    def _road(self, street: int) -> tuple[int, float]:
        """Phase of the driving cycle and speed limit (km/h) of a street."""
        s = self.streets[street]
        return s.road.cycle_phase, s.speed_limit_km_h

    def _street_costs(self, profile: DrivingProfile) -> list[int]:
        """Travel time along each street, in microseconds."""
        if profile not in self._costs:
            roads = [self._road(i) for i in range(len(self.streets))]
            pace = {
                road: sum(t for _, t in profile.pace(*road)) * 60.0 * _MICROSECONDS
                for road in set(roads)
            }
            self._costs[profile] = [
                round(length * pace[road])
                for length, road in zip(self._length, roads, strict=True)
            ]
        return self._costs[profile]

    def _links_of(self, profile: DrivingProfile) -> tuple[_Links, _Links]:
        """Links between the crossings in, and against, the direction of travel."""
        if profile not in self._links:
            costs = self._street_costs(profile)
            onward, backward = (
                [[(j, costs[k], k) for j, k in links] for links in neighbors]
                for neighbors in (self._next, self._before)
            )
            self._links[profile] = onward, backward
        return self._links[profile]

    def _exits(
        self, position: StreetPosition, street_costs: list[int]
    ) -> list[tuple[int, int]]:
        """Crossings directly reachable from a position, and the time to them."""
        i, share = position
        s, cost = self.streets[i], street_costs[i]
        exits = [(s.end, round((1.0 - share) * cost))]
        if not s.one_way or share * self._length[i] <= _AT_CROSSING_M:
            exits.append((s.start, round(share * cost)))
        return exits

    def _entries(
        self, position: StreetPosition, street_costs: list[int]
    ) -> list[tuple[int, int]]:
        """Crossings from which a position is directly reachable, and the time."""
        i, share = position
        s, cost = self.streets[i], street_costs[i]
        entries = [(s.start, round(share * cost))]
        if not s.one_way or (1.0 - share) * self._length[i] <= _AT_CROSSING_M:
            entries.append((s.end, round((1.0 - share) * cost)))
        return entries

    def _find_routes(
        self, points: Sequence[Point], profile: DrivingProfile
    ) -> RouteTable:
        """
        Find the lengths and times of the fastest routes between all points, and keep
        only what is needed to trace a route later.
        """
        street_costs = self._street_costs(profile)
        places = [self.locate(point) for point in points]
        entries = [self._entries(place, street_costs) for place in places]
        targets = {i for entry in entries for i, _ in entry}
        # the crossing before each place, for both directions of its street
        before = np.array([[entry[0], entry[-1]] for entry in entries])
        crossings, rests = before[..., 0], before[..., 1]
        streets = np.array([place.street for place in places])
        shares = np.array([place.share for place in places])
        at_start = np.array([s.start for s in self.streets])[streets]
        rows = np.arange(len(places))

        roads = {road: i for i, road in enumerate(sorted(self._roads))}
        minutes_per_m = np.array([sum(t for _, t in profile.pace(*r)) for r in roads])
        road_of = np.array([roads[self._road(i)] for i in range(len(self.streets))])

        def _meters(street: np.ndarray, share: np.ndarray | float) -> np.ndarray:
            """Length on each road (column) of a part of each given street (row)."""
            meters = np.zeros((len(street), len(roads)))
            meters[np.arange(len(street)), road_of[street]] = (
                self.lengths[street] * share
            )
            return meters

        distances, times = np.zeros((2, len(places), len(places)))
        # crossing at the end of each route, or -1 if it stays on one street
        last = np.empty((len(places), len(places)), dtype=np.int32)
        previous = np.empty((len(places), len(self.crossings)), dtype=np.int32)
        ends = np.array([(s.start, s.end) for s in self.streets])
        for row, beg in enumerate(places):
            cost, way = self._search(
                self._exits(beg, street_costs), targets, self._links_of(profile)[0]
            )
            previous[row] = way
            costs = np.array(cost)[crossings] + rests
            choice = np.argmin(costs, axis=1)
            last[row] = crossings[rows, choice]
            # sum up the lengths from each crossing back to the first one, by adding
            # those of twice as many streets in every step
            nodes = np.arange(len(self.crossings))
            is_reached = previous[row] >= 0
            street = np.where(is_reached, previous[row], 0)
            parent = np.where(is_reached, ends[street].sum(1) - nodes, nodes)
            meters = _meters(street, is_reached.astype(float))
            for i, _ in self._exits(beg, street_costs):
                if not is_reached[i]:
                    is_start = self.streets[beg.street].start == i
                    share = beg.share if is_start else 1.0 - beg.share
                    meters[i, road_of[beg.street]] = self._length[beg.street] * share
            first = np.where(is_reached, 0.0, 1.0)[:, None] * meters
            meters -= first
            while (parent[parent] != parent).any():
                meters += meters[parent]
                parent = parent[parent]
            meters = np.where(is_reached[:, None], meters + first[parent], first)
            to_end = np.where(at_start == last[row], shares, 1.0 - shares)
            total = meters[last[row]] + _meters(streets, to_end)
            distances[row] = total.sum(1)
            times[row] = total @ minutes_per_m
            for column in np.flatnonzero(streets == beg.street):
                end = places[column]
                if self._is_direct(beg, end, int(costs[column].min()), profile):
                    route = self._direct_route(beg, end, profile)
                    last[row, column] = -1
                    distances[row, column] = route.distance_m
                    times[row, column] = route.time_min

        def _route(i: int, j: int) -> StreetRoute:
            if last[i, j] < 0:
                return self._direct_route(places[i], places[j], profile)
            return self._trace(
                places[i], places[j], int(last[i, j]), previous[i], profile
            )

        return RouteTable(distances, times, _route)

    @staticmethod
    def _search(
        starts: list[tuple[int, int]], targets: set[int] | None, links: _Links
    ) -> tuple[list[int], list[int]]:
        """
        Dijkstra's algorithm, until all targets are reached.

        Args:
            starts: Crossings to start from, and the time at which each is reached.
            targets: Crossings to reach. None = all.
            links: Links between the crossings, see _links_of. With those against the
                direction of travel, the result are the times from everywhere to the
                starts.

        Returns:
            list[int]: Time of the fastest route to each crossing; -1 = not visited.
            list[int]: The last street on this route; -1 = started here.
        """
        cost = [-1] * len(links)
        previous = [-1] * len(links)
        best = [math.inf] * len(links)
        missing = set(range(len(links)) if targets is None else targets)
        queue = [(c, i, -1) for i, c in starts]
        heapq.heapify(queue)
        push, pop = heapq.heappush, heapq.heappop
        while queue and missing:
            c, i, street = pop(queue)
            if cost[i] >= 0:
                continue
            cost[i] = c
            previous[i] = street
            missing.discard(i)
            for j, time, k in links[i]:
                if cost[j] < 0 and (arrival := c + time) <= best[j]:
                    best[j] = arrival
                    push(queue, (arrival, j, k))
        return cost, previous

    def _is_direct(
        self,
        beg: StreetPosition,
        end: StreetPosition,
        other_cost: int,
        profile: DrivingProfile,
    ) -> bool:
        """
        Whether the fastest route stays on one street, given the travel time of the
        fastest one that leaves it.
        """
        if beg.street != end.street:
            return False
        ahead = end.share - beg.share
        direct = round(abs(ahead) * self._street_costs(profile)[beg.street])
        is_allowed = (
            not self.streets[beg.street].one_way
            or ahead * self._length[beg.street] >= -_AT_CROSSING_M
        )
        return is_allowed and direct <= other_cost

    def _direct_route(
        self, beg: StreetPosition, end: StreetPosition, profile: DrivingProfile
    ) -> StreetRoute:
        """Return the route between two positions on the same street."""
        meters = abs(end.share - beg.share) * self._length[beg.street]
        return StreetRoute(
            {self._road(beg.street): meters},
            profile,
            lambda: _distinct(self._part(beg.street, beg.share, end.share)),
        )

    def _trace(
        self,
        beg: StreetPosition,
        end: StreetPosition,
        crossing: int,
        previous: Sequence[int] | np.ndarray,
        profile: DrivingProfile,
    ) -> StreetRoute:
        """
        Build the route to a position from the result of a search.

        Args:
            beg: Where the route starts.
            end: Where the route ends.
            crossing: The last crossing on the route.
            previous: The street before each crossing, see _search.
            profile: How the vehicle drives.
        """
        way = []  # (crossing, street before it), from the last crossing to the first
        i = crossing
        while (street := int(previous[i])) >= 0:
            way.append((i, street))
            s = self.streets[street]
            i = s.start if s.end == i else s.end
        first = i

        def _to(street: int, share: float, i: int) -> float:
            """Share of a street between a position and one of its crossings."""
            return share if self.streets[street].start == i else 1.0 - share

        length_by_road: dict[tuple[int, float], float] = {}
        for street, share in (
            (beg.street, _to(beg.street, beg.share, first)),
            *((street, 1.0) for _, street in reversed(way)),
            (end.street, _to(end.street, end.share, crossing)),
        ):
            road = self._road(street)
            meters = share * self._length[street]
            length_by_road[road] = length_by_road.get(road, 0.0) + meters

        def _points() -> list[Point]:
            at = 0.0 if self.streets[beg.street].start == first else 1.0
            points = self._part(beg.street, beg.share, at)
            for i, street in reversed(way):
                line = self.line(street)
                points += line if self.streets[street].end == i else line[::-1]
            at = 0.0 if self.streets[end.street].start == crossing else 1.0
            return _distinct(points + self._part(end.street, at, end.share))

        return StreetRoute(length_by_road, profile, _points)

    # --- plotting and serialization --------------------------------------------------

    def plot(self, ax: Axes) -> None:
        """
        Draw the land uses and streets behind everything else, faster roads wider and
        darker.
        """
        if self.has_land_uses:
            blocks = [b for b in self.blocks() if b.land_use is not None]
            ax.add_collection(
                PolyCollection(
                    [b.outline for b in blocks],
                    facecolors=[
                        _LAND_USE_COLORS[b.land_use] for b in blocks if b.land_use
                    ],
                    zorder=-3,
                )
            )
        # full width up to a side of 3 km, then thinner to keep the streets apart
        scale = min(1.0, (3_000.0 / self.side_m) ** 0.8)
        for road, (color, width) in _LINE_STYLE.items():
            lines = [self.line(i) for i, s in enumerate(self.streets) if s.road == road]
            ax.add_collection(
                LineCollection(
                    lines,
                    colors=color,
                    linewidths=scale * width,
                    capstyle="round",
                    zorder=-2,
                )
            )

    def land_use_colors(self) -> dict[LandUse, str]:
        """Return the color of each land use on the map, see plot."""
        present = {use for s in self.streets for use in (s.left, s.right)}
        return {u: color for u, color in _LAND_USE_COLORS.items() if u in present}

    @cached_property
    def checksum(self) -> str:
        """SHA-256 checksum of the map, by which instances recognize their map file."""
        return checksum_of(self.to_dict())

    @classmethod
    def from_json(cls, path: str | Path) -> StreetMap:
        """Load a street map from a file of to_json()."""
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
        streets = cls.from_dict(data)
        streets.origin = data.get("origin")
        return streets

    def to_json(self, path: str | Path) -> str:
        """Save the street map to a JSON file and return the file path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(self.to_dict() | {"origin": self.origin}, file)
        return str(path)

    @classmethod
    def from_dict(cls, data: dict) -> StreetMap:
        """Create a street map from its serialized form."""
        uses = [LandUse(name) for name in data["land_uses"]]
        return cls(
            crossings=[(float(x), float(y)) for x, y in data["crossings"]],
            streets=[
                Street(
                    int(start),
                    int(end),
                    float(limit),
                    RoadClass(road),
                    one_way,
                    float(demand),
                    tuple(zip(bends[::2], bends[1::2], strict=True)),
                    *(None if i is None else uses[i] for i in sides),
                )
                for start, end, limit, road, one_way, demand, bends, *sides in data[
                    "streets"
                ]
            ],
            area=tuple(data["area"]) if "area" in data else None,
        )

    def to_dict(self) -> dict:
        """Return a JSON-serializable form."""
        uses = list(self.land_use_colors())
        number = {use: i for i, use in enumerate(uses)}
        data = {
            "land_uses": [str(use) for use in uses],
            "crossings": [list(c) for c in self.crossings],
            "streets": [
                [
                    *(s.start, s.end, s.speed_limit_km_h, str(s.road), s.one_way),
                    s.demand,
                    [value for bend in s.bends for value in bend],
                    *(None if u is None else number[u] for u in (s.left, s.right)),
                ]
                for s in self.streets
            ],
        }
        x, y = zip(*self.crossings, strict=True)
        if self.area != (min(x), min(y), max(x), max(y)):
            data["area"] = list(self.area or ())
        return data


def _distinct(points: list[Point]) -> list[Point]:
    """Drop points that repeat the one before, e.g., a stop right at a crossing."""
    kept = points[:1]
    for point in points[1:]:
        if math.dist(kept[-1], point) > _AT_CROSSING_M:
            kept.append(point)
    return kept


# Streets ending this close (m) to the edge of the map lead beyond it.
_EDGE_M = 45.0


def find_blocks(
    crossings: Sequence[Point],
    streets: Sequence[Street],
    area: tuple[float, float, float, float],
) -> list[Block]:
    """
    Return the pieces of land between the streets in an area, see StreetMap. The edge of the map closes those that
    lie next to it. Highways and ramps are left out, as other roads pass over or under them.
    """
    nodes = list(crossings)
    # lines between two nodes, with the index of the street, or -1 for the edge
    lines: list[tuple[int, int, list[Point], int]] = [
        (s.start, s.end, [crossings[s.start], *s.bends, crossings[s.end]], i)
        for i, s in enumerate(streets)
        if s.road.allows_stops
    ]
    degree = Counter(node for line in lines for node in line[:2])
    for a, b in _edge_lines(nodes, degree, area):
        lines.append((a, b, [nodes[a], nodes[b]], -1))
    # walk along each line in both directions, always taking the leftmost way ahead
    around: list[list[tuple[float, int, bool]]] = [[] for _ in nodes]
    for k, (a, b, points, _) in enumerate(lines):
        for node, first, second, forward in (
            (a, points[0], next(p for p in points if p != points[0]), True),
            (b, points[-1], next(p for p in points[::-1] if p != points[-1]), False),
        ):
            angle = math.atan2(second[1] - first[1], second[0] - first[0])
            around[node].append((angle, k, forward))
    follower: dict[tuple[int, bool], tuple[int, bool]] = {}
    for leaving in around:
        leaving.sort()
        for before, (_, k, forward) in zip(
            [*leaving[-1:], *leaving[:-1]], leaving, strict=True
        ):
            follower[k, not forward] = before[1:]
    blocks = []
    seen: set[tuple[int, bool]] = set()
    for start in follower:
        if start in seen:
            continue
        outline: list[Point] = []
        sides = []
        step = start
        while step not in seen:
            seen.add(step)
            k, forward = step
            *_, points, street = lines[k]
            outline += points[:-1] if forward else points[:0:-1]
            if street >= 0:
                sides.append((street, forward))
            step = follower[step]
        size = sum(
            (a[0] * b[1] - b[0] * a[1]) / 2
            for a, b in zip(outline, [*outline[1:], outline[0]], strict=True)
        )
        if size < 1.0 or not sides:  # the outside, clockwise, or no land in between
            continue
        uses = Counter(
            use
            for street, is_left in sides
            if (use := streets[street].left if is_left else streets[street].right)
        )
        land_use = uses.most_common(1)[0][0] if uses else None
        blocks.append(Block(outline, sides, land_use))
    return blocks


def _edge_lines(
    nodes: list[Point], degree: Counter[int], area: tuple[float, float, float, float]
) -> list[tuple[int, int]]:
    """
    Connect all streets that lead beyond the map along its edge.

    Args:
        nodes: Crossings. The corners of the map and the places where streets reach its
            edge are added.
        degree: Number of streets at each crossing.
        area: The edges of the map, see StreetMap.

    Returns:
        list[tuple[int, int]]: Pairs of nodes.
    """
    x0, y0, x1, y1 = area
    width, height = x1 - x0, y1 - y0
    # position along the edge, counterclockwise from the lower left corner
    stops: list[tuple[float, int]] = []
    lines = []
    for node, count in list(degree.items()):
        x, y = nodes[node]
        gap, side = min((y - y0, 0), (x1 - x, 1), (y1 - y, 2), (x - x0, 3))
        if count != 1 or gap > _EDGE_M:
            continue
        spot = [(x, y0), (x1, y), (x, y1), (x0, y)][side]
        along = [
            *(x - x0, width + y - y0),
            *(width + height + x1 - x, 2 * width + height + y1 - y),
        ][side]
        if spot != (x, y):
            nodes.append(spot)
            lines.append((node, len(nodes) - 1))
            node = len(nodes) - 1
        stops.append((along, node))
    if not stops:
        return []
    for along, corner in (
        (0.0, (x0, y0)),
        (width, (x1, y0)),
        (width + height, (x1, y1)),
        (2 * width + height, (x0, y1)),
    ):
        nodes.append(corner)
        stops.append((along, len(nodes) - 1))
    ring = [node for _, node in sorted(stops)]
    ring = [
        a
        for a, b in zip(ring, [*ring[1:], ring[0]], strict=True)
        if nodes[a] != nodes[b]
    ]
    return lines + list(zip(ring, [*ring[1:], ring[0]], strict=True))
