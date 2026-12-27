"""
Generated towns: street maps that look like a grid city, an old town, or a small town.

The streets follow a tensor field (Chen et al. 2008): at every point, it has two
directions at right angles, one for each family of streets. A constant field gives a
grid, a circular one gives rings and radial roads, and several fields can be mixed.
"""

from __future__ import annotations

import heapq
import itertools
import math
import random
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from typing import NamedTuple

import numpy as np

from .core import Validator
from .streets import LandUse, Point, RoadClass, Street, StreetMap, find_blocks

_CELL_M = 20.0  # resolution of the fields
_STEP_M = 20.0  # step length when tracing streets
_MERGE_M = 12.0  # crossings closer than this become one
_EDGE_M = 45.0  # roads ending this close to the edge leave the map
_LANES_M = 12.0  # distance of the two sides of a highway from its middle
_RAMP_ON_HIGHWAY_M = 200.0  # distance of the ramps from the crossing of both roads
_RAMP_ON_ROAD_M = 120.0
_OPEN = 0.3  # share of the spare side streets between two quarters that stay
_COLLECTOR_M = 300.0  # shortest collector street


class TownGenerationError(RuntimeError):
    """Raised when no valid street map was found."""


@dataclass(frozen=True)
class TownStyle:
    """
    Settings of a town. Start from grid_city(), old_town(), or small_town(), and change
    single settings with dataclasses.replace().

    Attributes:
        side_m: Side length of the square map.
        street_spacing_m: Distance between side streets.
        center_spacing_m: Distance between side streets in the center.
        block_aspect: Length of a block relative to its width. The distances above are the
            width.
        main_spacing_m: Distance between main roads.
        has_square: Whether the town has a central square. Otherwise, all streets form a
            grid.
        ring_reach_m: How far from the square (m) the streets run in rings around it.
        around_share: Chance that the main roads pass around the center instead of leading
            to its square. Only for towns with a town_radius_m.
        nr_districts: Number of districts whose streets have their own direction.
        irregularity: How much the direction of the streets varies (rad).
        winding: How much side streets bend between two crossings: standard deviation of
            the offset in their middle, as a share of their length.
        town_radius_m: Radius of the town. None = the town covers the whole map.
        nr_villages: Smallest and largest number of villages around the town.
        village_radius_m: Radius of a village.
        has_highway: Whether a highway passes the town. It has one or two junctions with
            country roads, each with four ramps, and no other connection.
        four_way_share: Largest share of crossings where four streets meet. Side streets
            are left out until it is reached.
        dead_end_share: Share of dead ends among crossings and dead ends. Side streets
            are cut until it is reached. Streets that leave the map do not count.
        quarter_m: Size (m) of the quarters. Between two quarters, most side streets are left
            out, as if a wall, a railway, or fields were there. All places can still be
            reached, and main roads still connect the quarters. None = no quarters.
        one_way_share: Share of side streets that are one-way. Some are opened again in both
            directions, so that all places can be reached.
        one_way_main_share: Share of main roads in towns that are one-way. A road is only
            one-way if there is a legal way back that is at most three times as long.
        one_way_collector_share: The same for collector streets.
        collector_share: Share of collector streets in the length of all streets in towns
            and villages. They gather the traffic of side streets and lead to a main road.
        center_radius_m: Radius of the center. Demand falls with the distance from the
            center, to about a third at this radius.
        has_lanes: Whether the side streets of the center are narrow lanes, which are the
            only one-way streets then.
        street_limit_km_h: Speed limit of side streets.
        collector_limit_km_h: Speed limit of collector streets.
        main_limit_km_h: Speed limit of main roads.
        country_limit_km_h: Speed limit of roads between towns and villages.
        highway_limit_km_h: Speed limit of highways.
        ramp_limit_km_h: Speed limit of the ramps of highways.
    """

    side_m: float
    street_spacing_m: float
    center_spacing_m: float
    main_spacing_m: float
    block_aspect: float
    has_square: bool
    nr_districts: int
    irregularity: float
    winding: float
    four_way_share: float
    dead_end_share: float
    one_way_share: float
    center_radius_m: float
    ring_reach_m: float = 1_000.0
    around_share: float = 0.0
    town_radius_m: float | None = None
    nr_villages: tuple[int, int] = (0, 0)
    village_radius_m: float = 550.0
    has_highway: bool = False
    has_lanes: bool = False
    quarter_m: float | None = None
    collector_share: float = 0.0
    one_way_main_share: float = 0.0
    one_way_collector_share: float = 0.0
    street_limit_km_h: float = 30.0
    collector_limit_km_h: float = 30.0
    main_limit_km_h: float = 50.0
    country_limit_km_h: float = 100.0
    highway_limit_km_h: float = 130.0
    ramp_limit_km_h: float = 50.0

    def __post_init__(self) -> None:
        for name in (
            *("side_m", "street_spacing_m", "center_spacing_m", "main_spacing_m"),
            *("village_radius_m", "center_radius_m", "street_limit_km_h"),
            "ring_reach_m",
            "collector_limit_km_h",
            *("main_limit_km_h", "country_limit_km_h", "highway_limit_km_h"),
            "ramp_limit_km_h",
        ):
            Validator.is_positive(name, getattr(self, name))
        if self.quarter_m is not None and self.quarter_m < 100.0:
            raise ValueError("quarter_m must be at least 100 m")
        for name in (
            *("four_way_share", "dead_end_share", "one_way_share"),
            *("one_way_main_share", "one_way_collector_share", "around_share"),
        ):
            Validator.is_between(name, getattr(self, name), 0.0, 1.0)
        Validator.is_between("collector_share", self.collector_share, 0.0, 0.3)
        Validator.is_between("block_aspect", self.block_aspect, 1.0, 4.0)
        Validator.is_non_negative("nr_districts", self.nr_districts)
        Validator.is_non_negative("irregularity", self.irregularity)
        Validator.is_between("winding", self.winding, 0.0, 0.2)
        if self.side_m < 3 * self.main_spacing_m:
            raise ValueError("side_m must be at least three times main_spacing_m")
        if min(self.street_spacing_m, self.center_spacing_m) < 2 * _CELL_M:
            raise ValueError(f"streets must be at least {2 * _CELL_M:.0f} m apart")
        low, high = self.nr_villages
        object.__setattr__(self, "nr_villages", (int(low), int(high)))
        if not 0 <= low <= high:
            raise ValueError("nr_villages must be an increasing range")
        if self.town_radius_m is None:
            if high > 0 or self.has_highway:
                raise ValueError("villages and highways need a town_radius_m")
        elif not 300.0 <= self.town_radius_m <= 0.35 * self.side_m:
            raise ValueError("town_radius_m must be from 300 m to 35% of side_m")
        elif not self.has_square:
            raise ValueError("a town with a town_radius_m needs has_square=True")

    @classmethod
    def grid_city(cls) -> TownStyle:
        """A large North American city with a grid, such as Chicago (12 x 12 km)."""
        return cls(
            side_m=12_000.0,
            street_spacing_m=68.0,
            center_spacing_m=62.0,
            block_aspect=3.1,
            main_spacing_m=800.0,
            has_square=False,
            nr_districts=3,
            irregularity=0.0,
            winding=0.0,
            four_way_share=0.47,
            dead_end_share=0.07,
            one_way_share=0.3,
            collector_share=0.15,
            center_radius_m=2_500.0,
        )

    @classmethod
    def old_town(cls) -> TownStyle:
        """A European city that grew around its old center, such as Munich (10 x 10 km)."""
        return cls(
            side_m=10_000.0,
            street_spacing_m=85.0,
            center_spacing_m=60.0,
            block_aspect=1.4,
            main_spacing_m=750.0,
            has_square=True,
            nr_districts=14,
            irregularity=0.7,
            winding=0.2,
            four_way_share=0.265,
            dead_end_share=0.075,
            one_way_share=0.7,
            collector_share=0.1,
            one_way_main_share=0.33,
            one_way_collector_share=0.32,
            center_radius_m=1_800.0,
            ring_reach_m=600.0,
            has_lanes=True,
        )

    @classmethod
    def small_town(cls) -> TownStyle:
        """A small town with villages and country roads (8 x 8 km)."""
        return cls(
            side_m=8_000.0,
            street_spacing_m=90.0,
            center_spacing_m=42.0,
            block_aspect=1.0,
            main_spacing_m=700.0,
            has_square=True,
            nr_districts=0,
            irregularity=1.0,
            winding=0.1,
            four_way_share=0.13,
            dead_end_share=0.28,
            quarter_m=300.0,
            one_way_share=0.0,
            center_radius_m=700.0,
            ring_reach_m=200.0,
            around_share=0.5,
            town_radius_m=1_000.0,
            nr_villages=(2, 4),
        )

    def make_map(self, seed: int) -> StreetMap:
        """
        Generate a street map. The same style and seed always give the same map.

        Raises:
            TownGenerationError: If no valid map was found, see its message.
        """
        problem = ""
        for attempt in range(_MAX_ATTEMPTS):
            try:
                crossings, streets = _Town(self, seed + 1_000_003 * attempt).build()
            except TownGenerationError as excp:
                problem = str(excp)
                continue
            origin = {"style": self.to_dict(), "seed": seed}
            area = 0.0, 0.0, self.side_m, self.side_m
            return StreetMap(crossings, streets, origin, area)
        raise TownGenerationError(
            f"no valid map found in {_MAX_ATTEMPTS} attempts. Last problem: {problem}"
        )

    @classmethod
    def from_dict(cls, data: dict) -> TownStyle:
        """Create a style from the output of to_dict()."""
        return cls(**data)

    def to_dict(self) -> dict:
        """Return a JSON-serializable representation."""
        return asdict(self) | {"nr_villages": list(self.nr_villages)}


_MAX_ATTEMPTS = 10


class _Line(NamedTuple):
    """
    A road as traced, before it is split at its crossings.

    Attributes:
        family: Which of the two directions of the field it follows; -1 for a planned road.
        kind: _SIDE or _MAIN.
        points: Its points.
    """

    family: int
    kind: int
    points: list[Point]


class _Piece(NamedTuple):
    """Part of a line between two nodes. It can be used from its first to its last node,
    and also backwards unless it is one-way. Its kind can also be _COLLECTOR."""

    kind: int
    line: int


_SIDE, _COLLECTOR, _MAIN = 0, 1, 2
_Edges = dict[tuple[int, int], _Piece]


def _heading(a: Point, b: Point) -> Point:
    """Unit vector from a to b."""
    length = math.dist(a, b)
    return (b[0] - a[0]) / length, (b[1] - a[1]) / length


def _rounded(x: float, y: float) -> Point:
    """
    Round to 1 mm. Without this, the tiny differences between the math libraries of
    operating systems could add up to another map.
    """
    return round(float(x), 3), round(float(y), 3)


class _Town:
    """Builds one candidate for a street map."""

    def __init__(self, style: TownStyle, seed: int) -> None:
        self.style = style
        self.rng = random.Random(seed)
        self.side = style.side_m
        self.n = math.ceil(self.side / _CELL_M) + 1
        axis = np.arange(self.n) * _CELL_M
        self.x, self.y = np.meshgrid(axis, axis, indexing="ij")
        self.lines: list[_Line] = []
        self.center = self._near_center()
        self.passes_around = (
            style.town_radius_m is not None and self.rng.random() < style.around_share
        )
        self.villages: list[Point] = []
        self.built_up: np.ndarray | None = None
        self.highway: list[Point] = []  # its middle
        # places without, or with only a few side streets, and their radius
        self.parks: list[tuple[Point, float]] = []
        self.industry: list[tuple[Point, float]] = []

    # --- fields ----------------------------------------------------------------------

    def _near_center(self) -> Point:
        """A point close to the center of the map."""
        return _rounded(*(self.side * self.rng.uniform(0.46, 0.54) for _ in range(2)))

    def _index(self, point: Point) -> tuple[int, int]:
        """Cell of a point."""
        last = self.n - 1
        i, j = int(point[0] / _CELL_M + 0.5), int(point[1] / _CELL_M + 0.5)
        # called very often, and points are mostly inside
        if not 0 <= i <= last:
            i = min(last, max(0, i))
        if not 0 <= j <= last:
            j = min(last, max(0, j))
        return i, j

    def _contains(self, point: Point) -> bool:
        """Whether a point lies on the map."""
        return 0.0 <= point[0] <= self.side and 0.0 <= point[1] <= self.side

    def _at_edge(self, point: Point) -> bool:
        """Whether a road that ends here leaves the map."""
        return min(*point, self.side - point[0], self.side - point[1]) <= _EDGE_M

    def _distance_to(self, point: Point) -> np.ndarray:
        """Distance of every cell to a point."""
        distance: np.ndarray = np.hypot(self.x - point[0], self.y - point[1])
        return distance

    def _noise(self, scale: float) -> np.ndarray:
        """Smooth random values from -1 to 1 that change over a distance of scale (m)."""
        m = int(self.side / scale) + 3
        grid = np.array(
            [[self.rng.uniform(-1.0, 1.0) for _ in range(m)] for _ in range(m)]
        )
        u, v = self.x / scale, self.y / scale
        i, j = u.astype(int), v.astype(int)
        a, b = u - i, v - j
        a, b = a * a * (3 - 2 * a), b * b * (3 - 2 * b)
        low = grid[i, j] * (1 - a) + grid[i + 1, j] * a
        high = grid[i, j + 1] * (1 - a) + grid[i + 1, j + 1] * a
        noise: np.ndarray = low * (1 - b) + high * b
        return noise

    def _set_directions(self) -> None:
        """Set the direction (rad) of the first family of streets in every cell."""
        style, rng = self.style, self.rng
        cos, sin = np.zeros_like(self.x), np.zeros_like(self.x)

        def _add_grid(center: Point, angle: float, reach: float, weight: float) -> None:
            nonlocal cos, sin
            part = weight * np.exp(-((self._distance_to(center) / reach) ** 2))
            cos = cos + part * math.cos(2 * angle)
            sin = sin + part * math.sin(2 * angle)

        distance = self._distance_to(self.center)
        if style.has_square:
            dx, dy = self.x - self.center[0], self.y - self.center[1]
            square = dx * dx + dy * dy + 1.0
            part = 2.0 * np.exp(-((distance / style.ring_reach_m) ** 2))
            cos = cos + part * (dy * dy - dx * dx) / square
            sin = sin - part * 2.0 * dx * dy / square
            if style.nr_districts == 0:  # the streets further away
                angle = rng.uniform(0.0, math.pi)
                cos = cos + 0.3 * math.cos(2 * angle)
                sin = sin + 0.3 * math.sin(2 * angle)
        else:
            cos = cos + 1.0
        for _ in range(style.nr_districts):
            while True:
                spot = (rng.uniform(0.0, self.side), rng.uniform(0.0, self.side))
                if math.dist(spot, self.center) > 0.27 * self.side:
                    break
            _add_grid(
                spot,
                # in a grid city, different from the main grid
                rng.uniform(0.0, math.pi)
                if style.has_square
                else rng.uniform(0.2, 1.37),
                (0.22 if style.has_square else 0.16) * self.side,
                1.0 if style.has_square else 2.0,
            )
        for village in self.villages:
            angle = math.atan2(village[1] - self.center[1], village[0] - self.center[0])
            _add_grid(village, angle, 1.2 * style.village_radius_m, 20.0)
        directions = 0.5 * np.arctan2(sin, cos)
        if style.irregularity > 0.0:
            # rings around the square stay closed if the streets do not wind there
            calm = np.clip((distance - 300.0) / 1_200.0, 0.0, 1.0)
            directions = directions + style.irregularity * calm * self._noise(900.0)
        self.directions = np.round(directions, 9)

    def _direction(self, point: Point, family: int) -> Point:
        """Unit vector of a family of streets at a point."""
        angle = float(self.directions[self._index(point)]) + family * math.pi / 2
        return math.cos(angle), math.sin(angle)

    def _is_built_up(self, point: Point) -> bool:
        """Whether a point lies in a town or village."""
        return self.built_up is None or bool(self.built_up[self._index(point)])

    # --- planned roads ---------------------------------------------------------------

    def _plan_square(self) -> None:
        """Surround the central square with streets, or main roads that lead to it."""
        turn = self.rng.uniform(0.0, math.pi / 2)
        self.corners = [
            _rounded(
                self.center[0] + 75.0 * math.cos(turn + i * math.pi / 2),
                self.center[1] + 75.0 * math.sin(turn + i * math.pi / 2),
            )
            for i in range(4)
        ]
        kind = _SIDE if self.passes_around else _MAIN
        self.lines.append(_Line(-1, kind, [*self.corners, self.corners[0]]))

    def _place_villages(self) -> None:
        """
        Find places for the villages, away from the town and from each other, but with
        two of them far apart: otherwise, the map would have no long trips.
        """
        style = self.style
        assert style.town_radius_m is not None
        nr_villages = self.rng.randint(*style.nr_villages)
        for _ in range(100):
            self.villages = self._sample_villages(nr_villages)
            longest = max(
                itertools.starmap(math.dist, itertools.combinations(self.villages, 2)),
                default=math.inf,
            )
            if longest > 0.65 * self.side:
                break
        else:
            raise TownGenerationError("the villages are too close to each other")
        margin = 0.25 * self._noise(700.0)
        self.built_up = np.zeros_like(self.x, dtype=bool)
        for spot, size in [
            (self.center, style.town_radius_m),
            *((village, style.village_radius_m) for village in self.villages),
        ]:
            self.built_up |= self._distance_to(spot) * (1.0 + margin) < size

    def _sample_villages(self, nr_villages: int) -> list[Point]:
        """Sample places that are away from the town and from each other."""
        style = self.style
        assert style.town_radius_m is not None
        radius = style.village_radius_m
        villages: list[Point] = []
        for _ in range(nr_villages):
            for _ in range(200):
                spot = _rounded(
                    self.rng.uniform(radius + 100.0, self.side - radius - 100.0),
                    self.rng.uniform(radius + 100.0, self.side - radius - 100.0),
                )
                gap = math.dist(spot, self.center) - style.town_radius_m - radius
                if gap > 400.0 and all(
                    math.dist(spot, other) > 2 * radius + 700.0 for other in villages
                ):
                    villages.append(spot)
                    break
            else:
                raise TownGenerationError("no space for all villages")
        return villages

    def _curve(self, stops: list[Point], swing: float) -> list[Point]:
        """A winding road through the given points."""
        road = [stops[0]]
        for a, b in itertools.pairwise(stops):
            length = math.dist(a, b)
            ux, uy = _heading(a, b)
            first, second = (self.rng.uniform(-swing, swing) * length for _ in range(2))
            steps = max(2, round(length / 60.0))
            for i in range(1, steps + 1):
                t = i / steps
                aside = first * math.sin(math.pi * t) + second * math.sin(
                    2 * math.pi * t
                )
                aside *= math.sin(math.pi * t)  # leaves and arrives straight
                x = a[0] + ux * length * t - uy * aside
                y = a[1] + uy * length * t + ux * aside
                road.append(_rounded(x, y))
        return road

    def _edge_point(self, start: Point, angle: float) -> Point:
        """Where a straight line from a point leaves the map."""
        dx, dy = math.cos(angle), math.sin(angle)
        limits = []
        for at, speed in zip(start, (dx, dy), strict=True):
            if abs(speed) > 1.0e-9:
                limits.append(((self.side if speed > 0 else 0.0) - at) / speed)
        reach = min(limits)
        x, y = start[0] + reach * dx, start[1] + reach * dy
        return _rounded(min(self.side, max(0.0, x)), min(self.side, max(0.0, y)))

    def _plan_country_roads(self) -> None:
        """
        Connect the town with all villages and with the edges of the map, and connect
        neighboring villages.
        """
        assert self.style.town_radius_m is not None

        def _angle(point: Point) -> float:
            return math.atan2(point[1] - self.center[1], point[0] - self.center[0])

        around = sorted(self.villages, key=_angle)
        roads: list[tuple[float, Point | None]] = [(_angle(v), v) for v in around]
        if not roads:
            roads.append((self.rng.uniform(-math.pi, math.pi), None))
        while len(roads) < max(3, len(around) + 1):  # fill the widest gaps
            roads.sort(key=lambda road: road[0])
            angles = [angle for angle, _ in roads]
            gaps = [
                (b - a, a)
                for a, b in itertools.pairwise([*angles, angles[0] + 2 * math.pi])
            ]
            gap, start = max(gaps)
            angle = start + gap * self.rng.uniform(0.4, 0.6)
            roads.append((math.remainder(angle, 2 * math.pi), None))
        starts = self._plan_town_roads([angle for angle, _ in roads])
        for (angle, village), first in zip(roads, starts, strict=True):
            edge = self._edge_point(village or self.center, angle)
            stops = [first, edge] if village is None else [first, village, edge]
            self.lines.append(_Line(-1, _MAIN, self._curve(stops, 0.08)))
        for a, b in zip(around, around[1:] + around[:1], strict=True):
            turn = (_angle(b) - _angle(a)) % (2 * math.pi)
            if a == b or turn > 0.9 * math.pi:
                continue
            near, far = math.dist(a, self.center), math.dist(b, self.center)
            bow = max(0.0, self.style.town_radius_m + 800.0 - (near + far) / 2)
            road = []
            for i in range(41):  # an arc around the town
                t = i / 40
                away = near + t * (far - near) + bow * math.sin(math.pi * t)
                angle = _angle(a) + t * turn
                road.append(
                    _rounded(
                        self.center[0] + away * math.cos(angle),
                        self.center[1] + away * math.sin(angle),
                    )
                )
            if all(map(self._contains, road)):
                self.lines.append(_Line(-1, _MAIN, road))

    def _plan_town_roads(self, angles: list[float]) -> list[Point]:
        """
        Plan the main roads inside the town. Returns where the country roads start that
        leave the town at the given angles (rad).
        """
        rng = self.rng
        assert self.style.town_radius_m is not None

        def _spot(angle: float, away: float) -> Point:
            return _rounded(
                self.center[0] + away * math.cos(angle),
                self.center[1] + away * math.sin(angle),
            )

        def _apart(a: float, b: float) -> float:
            return abs(math.remainder(a - b, 2 * math.pi))

        if self.passes_around:
            # a few roads around the center, which rarely follow a circle in real towns
            nr_corners = rng.randint(4, 5)
            turn = rng.uniform(0.0, 2 * math.pi)
            around = [
                turn + (i + rng.uniform(-0.2, 0.2)) * 2 * math.pi / nr_corners
                for i in range(nr_corners)
            ]
            corners = [
                _spot(angle, rng.uniform(0.4, 0.6) * self.style.town_radius_m)
                for angle in around
            ]
            for a, b in itertools.pairwise([*corners, corners[0]]):
                self.lines.append(_Line(-1, _MAIN, self._curve([a, b], 0.05)))
            return [
                corners[min(range(nr_corners), key=lambda i: _apart(around[i], angle))]
                for angle in angles
            ]
        # two roads that leave in opposite directions meet at the square, all others
        # join one of them before
        through = max(
            itertools.combinations(range(len(angles)), 2),
            key=lambda pair: _apart(angles[pair[0]], angles[pair[1]]),
        )
        gates = {}
        for k in through:
            gates[k] = _spot(
                angles[k] + rng.choice((-1.0, 1.0)) * rng.uniform(0.3, 0.7),
                rng.uniform(0.35, 0.6) * self.style.town_radius_m,
            )
            # from inside the square, to be sure to meet its edge
            ux, uy = _heading(self.center, gates[k])
            first = _spot(math.atan2(uy, ux), 45.0)
            self.lines.append(_Line(-1, _MAIN, self._curve([first, gates[k]], 0.08)))
        return [
            gates[min(through, key=lambda i: _apart(angles[i], angle))]
            for angle in angles
        ]

    def _plan_highway(self) -> None:
        """Find a way for a highway past the town that crosses two country roads."""
        assert self.style.town_radius_m is not None
        roads = [_without_straight_points(line.points) for line in self.lines]
        places = [
            (self.center, self.style.town_radius_m),
            *((village, self.style.village_radius_m) for village in self.villages),
        ]
        best_score = (0, 100.0)  # number of junctions, distance to towns and villages
        for _ in range(60):
            angle = self.rng.uniform(0.0, 2 * math.pi)
            away = self.style.town_radius_m + self.rng.uniform(500.0, 2_000.0)
            middle = (
                self.center[0] + away * math.cos(angle),
                self.center[1] + away * math.sin(angle),
            )
            if not self._contains(middle):
                continue
            ends = [
                self._edge_point(middle, angle + sign * math.pi / 2) for sign in (-1, 1)
            ]
            road = self._curve([ends[0], ends[1]], 0.06)
            gap = min(
                min(math.dist(p, place) for p in road) - radius
                for place, radius in places
            )
            if gap < 100.0 or not all(map(self._contains, road)):
                continue
            kept: list[Point] = []
            for point, _ in self._meetings(road, roads):
                if self._is_apart(point, kept):
                    kept.append(point)
            score = (min(2, len(kept)), gap)
            if score > best_score:
                self.highway, best_score = road, score
        if not self.highway:
            raise TownGenerationError("no space for the highway")

    def _meetings(
        self, highway: list[Point], roads: list[list[Point]]
    ) -> list[tuple[Point, int]]:
        """
        Return where roads cross the highway at an angle of at least 30 degrees, and the
        index of the road, the closest to the town first.
        """
        found = []
        for i, road in enumerate(roads):
            for a, b in itertools.pairwise(road):
                for c, d in itertools.pairwise(highway):
                    if (point := _intersection(a, b, c, d)) is not None:
                        (ux, uy), (vx, vy) = _heading(a, b), _heading(c, d)
                        if abs(ux * vy - uy * vx) >= 0.5:
                            found.append((point, i))
        return sorted(found, key=lambda at: math.dist(at[0], self.center))

    def _is_apart(self, point: Point, others: list[Point]) -> bool:
        """Whether a junction is 1 km away from all others, and not at the edge."""
        x, y = point
        return min(x, y, self.side - x, self.side - y) > 300.0 and all(
            math.dist(point, other) > 1_000.0 for other in others
        )

    def _place_parks_and_industry(self) -> None:
        """
        Choose places for parks, and for industry: at the edge of the town, with access to
        a main road.
        """
        style, rng = self.style, self.rng
        reach = style.town_radius_m or self.side / 2
        for _ in range(max(1, round(math.pi * reach**2 / 6.0e6))):
            for _ in range(100):
                spot = _rounded(
                    rng.uniform(0.0, self.side), rng.uniform(0.0, self.side)
                )
                away = math.dist(spot, self.center)
                if self._is_built_up(spot) and away > 0.2 * reach:
                    self.parks.append((spot, rng.uniform(0.04, 0.08) * reach))
                    break
        outside = [
            point
            for line in self.lines
            if line.kind == _MAIN
            for point in line.points
            if self._is_built_up(point)
            and 0.6 * reach < math.dist(point, self.center) <= reach
        ]
        if not outside:
            raise TownGenerationError("no space for industry at a main road")
        for _ in range(1 if style.town_radius_m else 3):
            radius = max(300.0, rng.uniform(0.12, 0.2) * reach)
            self.industry.append((rng.choice(outside), radius))

    # --- traced roads ----------------------------------------------------------------

    def _trace_streets(
        self, kind: int, spacing: np.ndarray, seeds: list[Point]
    ) -> None:
        """
        Trace streets of both families through the field, each at the given distance from
        the others of its family.

        Args:
            kind: _MAIN or _SIDE.
            spacing: Distance (m) between streets, for every cell.
            seeds: Where to start. Further streets start next to the ones already there.
        """
        shortest = 1.0 if kind == _MAIN else 1.6
        spacings = [
            spacing,
            spacing * (self.style.block_aspect if kind == _SIDE else 1),
        ]
        blocked = [np.zeros((self.n, self.n), dtype=bool) for _ in range(2)]
        if self.built_up is not None:
            blocked = [~self.built_up for _ in range(2)]
        if self.style.has_square:  # its first ring road is not too close
            free = 70.0 if kind == _SIDE else 0.45 * self.style.main_spacing_m
            blocked = [b | (self._distance_to(self.center) < free) for b in blocked]
        if kind == _SIDE:
            for spot, radius in self.parks:
                blocked = [b | (self._distance_to(spot) < radius) for b in blocked]
        masks: dict[int, np.ndarray] = {}

        def _block(family: int, points: list[Point]) -> None:
            """Keep other streets of the family away."""
            for i, j in dict.fromkeys(map(self._index, points)):
                r = round(
                    float(spacings[family][i, j])
                    * (0.6 if kind == _MAIN else 0.72)
                    / _CELL_M
                )
                if r not in masks:
                    q = np.arange(-r, r + 1)
                    masks[r] = q[:, None] ** 2 + q[None] ** 2 <= r * r
                i0, i1 = max(0, i - r), min(self.n, i + r + 1)
                j0, j1 = max(0, j - r), min(self.n, j + r + 1)
                part = masks[r][i0 - i + r : i1 - i + r, j0 - j + r : j1 - j + r]
                blocked[family][i0:i1, j0:j1] |= part

        queue: deque[tuple[int, Point]] = deque()

        def _offer(family: int, points: list[Point]) -> None:
            """Start further streets next to and across a street."""
            since_across = since_beside = 0.0
            for a, b in itertools.pairwise(points):
                length = math.dist(a, b)
                if length == 0.0:
                    continue
                since_across += length
                since_beside += length
                beside, across = (
                    float(spacings[f][self._index(a)]) for f in (family, 1 - family)
                )
                if since_across >= across:
                    since_across = 0.0
                    queue.append((1 - family, a))
                if since_beside >= beside:
                    since_beside = 0.0
                    ux, uy = _heading(a, b)
                    for side in (beside, -beside):
                        queue.append((family, (a[0] - side * uy, a[1] + side * ux)))

        for line in self.lines:
            for point, after in itertools.pairwise(line.points):
                # planned roads follow no family: compare with the field
                family = line.family
                if family < 0 and point != after:
                    along, field_x = _heading(point, after), self._direction(point, 0)
                    dot = along[0] * field_x[0] + along[1] * field_x[1]
                    family = 0 if abs(dot) > math.sqrt(0.5) else 1
                if family >= 0:
                    _block(family, [point])
            if line.family >= 0:
                _offer(line.family, line.points)
        queue.extend((family, seed) for seed in seeds for family in (0, 1))
        for line in self.lines:
            if line.family < 0:
                for point in line.points[:: 2 if kind == _SIDE else 6]:
                    queue.extend((family, point) for family in (0, 1))
        while queue:
            family, seed = queue.popleft()
            if not self._contains(seed) or blocked[family][self._index(seed)]:
                continue
            points = self._trace(
                _rounded(*seed), family, kind, blocked[family], spacings[family]
            )
            across = float(spacings[1 - family][self._index(seed)])
            if len(points) * _STEP_M < shortest * across:
                continue
            self.lines.append(_Line(family, kind, points))
            _block(family, points)
            _offer(family, points)

    def _trace(
        self,
        seed: Point,
        family: int,
        kind: int,
        blocked: np.ndarray,
        spacing: np.ndarray,
    ) -> list[Point]:
        """Follow a family of the field from a point in both directions."""
        path = [seed]
        turned = 0.0  # angle between both ends, the way around the center of a ring
        for side in (1.0, -1.0):
            half: list[Point] = []
            point, last = seed, None
            while len(half) * _STEP_M < 1.5 * self.side:
                ahead = self._step(point, family, last, side)
                if ahead is None:
                    break
                if last is not None:
                    turned += side * math.atan2(
                        last[0] * ahead[1] - last[1] * ahead[0],
                        last[0] * ahead[0] + last[1] * ahead[1],
                    )
                last = ahead
                point = _rounded(
                    point[0] + ahead[0] * _STEP_M, point[1] + ahead[1] * _STEP_M
                )
                if not self._contains(point) or blocked[self._index(point)]:
                    break
                near = 0.6 * float(spacing[self._index(point)])
                if len(half) * _STEP_M > 6.0 * near and math.dist(point, seed) < near:
                    half.append(seed)  # closed ring
                    return [seed, *half]
                if abs(turned) > 2.05 * math.pi:
                    break  # once around the center is enough
                if abs(turned) > 0.9 * math.pi:
                    so_far = [*path, *half]
                    recent = int(6.0 * near / _STEP_M)
                    if any(math.dist(point, old) < near for old in so_far[:-recent:2]):
                        break  # would become a spiral
                half.append(point)
            path = [*path, *half][::-1]
        return path

    def _step(
        self, point: Point, family: int, last: Point | None, side: float
    ) -> Point | None:
        """Direction of the next step, or None if the field turns too sharply."""
        x, y = self._direction(point, family)
        if last is None:
            x, y = side * x, side * y
        elif x * last[0] + y * last[1] < 0.0:
            x, y = -x, -y
        if last is not None and x * last[0] + y * last[1] < 0.7:
            return None
        middle = (point[0] + x * _STEP_M / 2, point[1] + y * _STEP_M / 2)
        if self._contains(middle):
            u, v = self._direction(middle, family)
            x, y = (u, v) if u * x + v * y > 0.0 else (-u, -v)
        return x, y

    def _finish_main_roads(self) -> None:
        """
        Continue every traced main road until it meets another one or the edge, unless it
        would run next to another one in the same direction.
        """
        owner = np.full((self.n, self.n), -1)

        def _mark(k: int, points: list[Point]) -> None:
            for a, b in itertools.pairwise(points):
                steps = max(1, math.ceil(math.dist(a, b) / 10.0))
                for i in range(steps + 1):
                    t = i / steps
                    spot = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
                    owner[self._index(spot)] = k

        for k, line in enumerate(self.lines):
            _mark(k, line.points)
        for k, line in enumerate(self.lines):
            if line.family < 0 or line.points[0] == line.points[-1]:
                continue
            points = line.points
            beside = np.array(
                [
                    point
                    for i, other in enumerate(self.lines)
                    if i != k and other.family == line.family
                    for point in other.points
                ]
            ).reshape(-1, 2)
            for _ in range(2):
                points = points[::-1]
                if self._at_edge(points[-1]):
                    continue
                tail: list[Point] = []
                nr_close = 0  # steps next to another road
                last: Point | None = _heading(points[-2], points[-1])
                point = points[-1]
                while len(tail) * _STEP_M < 1.5 * self.style.main_spacing_m:
                    last = self._step(point, line.family, last, 1.0)
                    if last is None:
                        break
                    point = _rounded(
                        point[0] + last[0] * _STEP_M, point[1] + last[1] * _STEP_M
                    )
                    if not self._contains(point):
                        points = points + tail
                        break
                    tail.append(point)
                    i, j = self._index(point)
                    near = owner[max(0, i - 1) : i + 2, max(0, j - 1) : j + 2]
                    met = near[(near >= 0) & (near != k)]
                    if met.size:
                        ahead = point[0] + last[0] * 60.0, point[1] + last[1] * 60.0
                        roads = [
                            self.lines[i].points for i in sorted(set(met.tolist()))
                        ]
                        way = _until([points[-1], *tail, _rounded(*ahead)], roads)
                        points = [*points, *way[1:]]
                        break
                    gaps = np.hypot(*(beside - point).T)
                    if gaps.size and gaps.min() < 0.4 * self.style.main_spacing_m:
                        nr_close += 1
                        if nr_close * _STEP_M > 0.4 * self.style.main_spacing_m:
                            break
            self.lines[k] = line._replace(points=points)
            _mark(k, points)

    # --- from lines to a street map --------------------------------------------------

    def build(self) -> tuple[list[Point], list[Street]]:
        """
        Return the crossings and streets of the town.

        Raises:
            TownGenerationError: If the random choices lead to an invalid map.
        """
        style = self.style
        if style.town_radius_m is not None:
            self._place_villages()
        self._set_directions()
        if style.has_square:
            self._plan_square()
        if style.town_radius_m is not None:
            self._plan_country_roads()
            if style.has_highway:
                self._plan_highway()
        else:
            seeds = [self.center]
            if style.has_square:
                turn = self.rng.uniform(0.0, 2 * math.pi)
                seeds = [
                    _rounded(
                        self.center[0] + 110.0 * math.cos(turn + i * math.pi / 3),
                        self.center[1] + 110.0 * math.sin(turn + i * math.pi / 3),
                    )
                    for i in range(6)
                ]
            self._trace_main_roads(seeds)
        away = self._distance_to(self.center) / style.center_radius_m
        self.spacing = style.center_spacing_m + (
            style.street_spacing_m - style.center_spacing_m
        ) * np.clip(away, 0.0, 1.0)
        self._place_parks_and_industry()
        for spot, radius in self.industry:  # large plots
            self.spacing[self._distance_to(spot) < radius] *= 1.8
        self._trace_streets(_SIDE, self.spacing, [])
        nodes, edges = self._split_lines()
        edges = self._without_stubs(nodes, edges)
        links = self._plan_collectors(nodes, edges)
        for edge in itertools.chain.from_iterable(links):
            edges[edge] = edges[edge]._replace(kind=_COLLECTOR)
        edges = self._thinned(nodes, edges)
        edges = self._without_loose_main_roads(nodes, edges)
        edges = self._without_spare_collectors(nodes, edges, links)
        crossings, streets = self._streets(nodes, edges)
        streets = self._with_land_uses(crossings, streets)
        return (
            self._with_highway(crossings, streets)
            if self.highway
            else (crossings, streets)
        )

    def _trace_main_roads(self, seeds: list[Point]) -> None:
        """Trace the main roads of a town that covers the whole map."""
        style = self.style
        spacing = np.full_like(self.x, style.main_spacing_m)
        if style.has_square:
            # radial roads first (family 1): they start at the square
            blocked = self._distance_to(self.center) < 70.0
            for seed in seeds:
                points = self._trace(seed, 1, _MAIN, blocked, 0.3 * spacing)
                self.lines.append(_Line(1, _MAIN, points))
                # they come close to each other only near the square
                for point in points:
                    if math.dist(point, self.center) > style.main_spacing_m:
                        near = self._distance_to(point) < 0.5 * style.main_spacing_m
                        blocked = blocked | near
            seeds = []
        self._trace_streets(_MAIN, spacing, seeds)
        self._finish_main_roads()

    def _split_lines(self) -> tuple[list[Point], _Edges]:
        """
        Split all lines at their crossings. The ends of side streets are extended to
        the next street, if there is one close ahead.
        """
        starts: list[Point] = []
        ends: list[Point] = []
        owners: list[int] = []
        added: dict[int, bool] = {}  # added segments, and whether they lead backwards
        for k, line in enumerate(self.lines):
            points = _without_straight_points(line.points, keep=self.villages)
            if line.kind == _SIDE and points[0] != points[-1]:
                for _ in range(2):
                    ux, uy = _heading(points[-2], points[-1])
                    # the streets across are as far apart as blocks are long, or wide
                    across = self.style.block_aspect if line.family == 0 else 1.0
                    reach = 0.95 * across * self._spacing_at(points[-1])
                    x, y = points[-1]
                    points = [*points, (x + ux * reach, y + uy * reach)][::-1]
                added[len(starts)] = True
                added[len(starts) + len(points) - 2] = False
            for a, b in itertools.pairwise(points):
                starts.append(a)
                ends.append(b)
                owners.append(k)
        cuts = self._cuts(np.array(starts), np.array(ends), np.array(owners))
        nodes: list[Point] = []
        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)

        def _node(point: Point) -> int:
            """Return the node at a point."""
            i, j = (math.floor(v / _MERGE_M) for v in point)
            for di, dj in itertools.product((0, -1, 1), repeat=2):
                for node in buckets.get((i + di, j + dj), ()):
                    if math.dist(nodes[node], point) < _MERGE_M:
                        return node
            nodes.append(point)
            buckets[i, j].append(len(nodes) - 1)
            return len(nodes) - 1

        edges: _Edges = {}
        # main roads first, so that side streets are moved to them and not vice versa
        order = sorted(range(len(owners)), key=lambda k: -self.lines[owners[k]].kind)
        for k in order:
            (x0, y0), (x1, y1) = starts[k], ends[k]
            line = self.lines[owners[k]]
            before = None
            shares = sorted({0.0, 1.0, *cuts[k]})
            if k in added:  # keep the part up to the first crossing
                if added[k]:
                    inner = [t for t in cuts[k] if t < 0.999]
                    shares = [max(inner), 1.0] if inner else []
                else:
                    inner = [t for t in cuts[k] if t > 0.001]
                    shares = [0.0, min(inner)] if inner else []
            for t in shares:
                point = _rounded(x0 + t * (x1 - x0), y0 + t * (y1 - y0))
                if not self._contains(point):
                    before = None
                    continue
                node = _node(point)
                is_new = (node, before) not in edges and (before, node) not in edges
                if before is not None and before != node and is_new:
                    edges[before, node] = _Piece(line.kind, owners[k])
                before = node
        return nodes, edges

    def _spacing_at(self, point: Point) -> float:
        """Distance (m) between side streets at a point."""
        return float(self.spacing[self._index(point)])

    def _cuts(
        self, starts: np.ndarray, ends: np.ndarray, owners: np.ndarray
    ) -> dict[int, set[float]]:
        """Return where other segments cross each segment, as shares of its length."""
        size = 120.0
        cells: dict[tuple[int, int], list[int]] = defaultdict(list)
        low = np.floor(np.minimum(starts, ends) / size).astype(int).tolist()
        high = np.floor(np.maximum(starts, ends) / size).astype(int).tolist()
        for segment, ((i0, j0), (i1, j1)) in enumerate(zip(low, high, strict=True)):
            for cell in itertools.product(range(i0, i1 + 1), range(j0, j1 + 1)):
                cells[cell].append(segment)
        pairs = []
        for members in cells.values():
            pairs.append(np.array(members)[np.stack(np.triu_indices(len(members), 1))])
        first, second = np.concatenate(pairs, axis=1)
        r, q = ends[first] - starts[first], ends[second] - starts[second]
        w = starts[second] - starts[first]
        cross = r[:, 0] * q[:, 1] - r[:, 1] * q[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (w[:, 0] * q[:, 1] - w[:, 1] * q[:, 0]) / cross
            u = (w[:, 0] * r[:, 1] - w[:, 1] * r[:, 0]) / cross
        slack = 1.0e-6
        hit = (np.abs(cross) > 1.0e-6) & (t > -slack) & (t < 1 + slack)
        hit &= (u > -slack) & (u < 1 + slack)
        result: dict[int, set[float]] = defaultdict(set)
        for k in map(int, np.flatnonzero(hit)):
            i, j = int(first[k]), int(second[k])
            result[i].add(round(min(1.0, max(0.0, float(t[k]))), 6))
            result[j].add(round(min(1.0, max(0.0, float(u[k]))), 6))
        return result

    def _without_stubs(self, nodes: list[Point], edges: _Edges) -> _Edges:
        """Remove short dead ends."""
        while True:
            neighbors = _neighbors(edges)
            remove: set[tuple[int, int]] = set()
            for node, around in neighbors.items():
                if len(around) != 1 or self._at_edge(nodes[node]):
                    continue
                path: list[tuple[int, int]] = []
                length, here = 0.0, node
                limit = 0.6 * self._spacing_at(nodes[node])
                while length <= limit:
                    ahead = [e for e in neighbors[here] if e not in path]
                    if not ahead or (path and len(neighbors[here]) != 2):
                        break
                    path.append(ahead[0])
                    length += math.dist(*(nodes[i] for i in ahead[0]))
                    here = sum(ahead[0]) - here
                if length <= limit:
                    remove.update(path)
            if not remove:
                return edges
            edges = {e: piece for e, piece in edges.items() if e not in remove}

    def _thinned(self, nodes: list[Point], edges: _Edges) -> _Edges:
        """
        Leave out side streets and turn others into dead ends, until the shares of
        four-way crossings and dead ends fit the style. All crossings stay connected.
        Parts of the map without a connection are removed.
        """
        groups = _Groups()
        for a, b in edges:
            groups.join(a, b)
        sizes = Counter(groups.of(a) for a, _ in edges)
        largest = max(sizes, key=lambda g: (sizes[g], -g))
        edges = {e: p for e, p in edges.items() if groups.of(e[0]) == largest}

        quarters = self._quarters_of(nodes)
        at_main = {n for e, p in edges.items() if p.kind != _SIDE for n in e}

        def _is_between(ends: tuple[int, int]) -> bool:
            """Whether a side street connects two quarters."""
            a, b = ends
            return bool(quarters[a] != quarters[b]) and not at_main.intersection(ends)

        # streets that are not needed to keep all crossings connected; long ones are left
        # out more often, as in real cities, where most streets between crossings are short
        def _rank(chain: list[tuple[int, int]]) -> tuple[int, bool, float]:
            length = sum(math.dist(nodes[a], nodes[b]) for a, b in chain)
            return (
                -min(edges[e].kind for e in chain),
                _is_between(_ends(chain)),
                length * self.rng.uniform(0.6, 1),
            )

        chains = sorted(_chains(edges), key=_rank)
        groups = _Groups()
        spare = [
            (chain, _ends(chain))
            for chain in chains
            if not groups.join(*_ends(chain))
            and all(edges[edge].kind == _SIDE for edge in chain)
        ][::-1]
        inside = []
        for chain, ends in spare:
            if _is_between(ends) and self.rng.random() >= _OPEN:
                for edge in chain:
                    del edges[edge]
            else:
                inside.append((chain, ends))
        spare = inside
        degree = Counter(node for edge in edges for node in edge)
        # streets that leave the map do not end there
        count = Counter(
            n for node, n in degree.items() if n > 1 or not self._at_edge(nodes[node])
        )

        def _change(node: int, by: int) -> None:
            count[degree[node]] -= 1
            degree[node] += by
            count[degree[node]] += 1

        def _share(of: int) -> float:
            nodes = sum(n for d, n in count.items() if d not in (0, 2))
            return sum(n for d, n in count.items() if min(d, 4) == of) / nodes

        kept = dict(edges)
        # cut streets at four-way crossings first, which leaves a three-way crossing
        for least in (4, 3):
            left = []
            for chain, (a, b) in spare:
                # the street stays connected with the smaller of its two crossings
                keep, leave = sorted((a, b), key=lambda node: (degree[node], node))
                fits = degree[leave] >= least
                if fits and _share(1) < self.style.dead_end_share:
                    for edge in chain:
                        del kept[edge]
                    self._add_dead_end(nodes, edges, chain, keep, kept)
                    _change(leave, -1)
                    count[1] += 1
                else:
                    left.append((chain, (a, b)))
            spare = left
        # first the streets between two four-way crossings, which leave two others
        for least in (8, 7):
            left = []
            for chain, (a, b) in spare:
                fits = degree[a] + degree[b] >= least and min(degree[a], degree[b]) > 2
                if fits and _share(4) > self.style.four_way_share:
                    for edge in chain:
                        del kept[edge]
                    _change(a, -1)
                    _change(b, -1)
                else:
                    left.append((chain, (a, b)))
            spare = left
        return kept

    def _quarters_of(self, nodes: list[Point]) -> np.ndarray:
        """Return the number of the quarter of each node, the one with the closest center."""
        size = self.style.quarter_m
        found = np.zeros(len(nodes), dtype=int)
        if size is None:
            return found
        centers: list[Point] = []
        for _ in range(round(20 * (self.side / size) ** 2)):
            spot = self.rng.uniform(0.0, self.side), self.rng.uniform(0.0, self.side)
            if all(math.dist(spot, center) > 0.8 * size for center in centers):
                centers.append(spot)
        away = np.full(len(nodes), math.inf)
        for k, center in enumerate(centers):
            gaps = np.hypot(*(np.array(nodes) - center).T)
            found[gaps < away] = k
            away = np.minimum(away, gaps)
        return found

    def _add_dead_end(
        self,
        nodes: list[Point],
        edges: _Edges,
        chain: list[tuple[int, int]],
        here: int,
        kept: _Edges,
    ) -> None:
        """Keep only the first part of a side street, seen from one of its ends."""
        if _ends(chain)[0] != here:
            chain = chain[::-1]
        rest = self.rng.uniform(0.5, 0.75) * sum(
            math.dist(nodes[a], nodes[b]) for a, b in chain
        )
        for edge in chain:
            there = sum(edge) - here
            length = math.dist(nodes[here], nodes[there])
            if length >= rest:
                (x0, y0), (x1, y1) = nodes[here], nodes[there]
                t = rest / length
                nodes.append(_rounded(x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
                kept[here, len(nodes) - 1] = edges[edge]
                return
            kept[edge] = edges[edge]
            rest -= length
            here = there
            if rest < 1.0:  # no tiny piece after the bend
                return

    def _without_loose_main_roads(self, nodes: list[Point], edges: _Edges) -> _Edges:
        """
        Turn main roads that do not end at another main road or at the edge into side
        streets, and those without a connection to the other main roads.
        """
        edges = dict(edges)
        while True:
            main = {e: p for e, p in edges.items() if p.kind == _MAIN}
            neighbors = _neighbors(main)
            loose = [
                chain
                for chain in _chains(main)
                if any(
                    len(neighbors[end]) == 1 and not self._at_edge(nodes[end])
                    for end in _ends(chain)
                )
            ]
            if not loose:
                break
            for chain in loose:
                for edge in chain:
                    edges[edge] = edges[edge]._replace(kind=_SIDE)
        groups = _Groups()
        for edge, piece in edges.items():
            if piece.kind == _MAIN:
                groups.join(*edge)
        sizes = Counter(groups.of(a) for (a, _), p in edges.items() if p.kind == _MAIN)
        if not sizes:
            raise TownGenerationError("no main road crosses the map")
        largest = max(sizes, key=lambda g: (sizes[g], -g))
        for edge, piece in edges.items():
            if piece.kind == _MAIN and groups.of(edge[0]) != largest:
                edges[edge] = piece._replace(kind=_SIDE)
        return edges

    # --- collector streets -----------------------------------------------------------

    def _urban_length(self, nodes: list[Point], edge: tuple[int, int]) -> float:
        """Length of a street, or 0 outside of towns and villages."""
        (x0, y0), (x1, y1) = nodes[edge[0]], nodes[edge[1]]
        inside = self._is_built_up(((x0 + x1) / 2, (y0 + y1) / 2))
        return math.dist((x0, y0), (x1, y1)) if inside else 0.0

    def _plan_collectors(
        self, nodes: list[Point], edges: _Edges
    ) -> list[list[tuple[int, int]]]:
        """
        Choose side streets that gather the traffic of others: long straight-on parts of
        a line that start at a main road and meet at least three other streets. The next
        one is always as far as possible from the main roads and collectors that run in
        the same direction. Returns the edges of each, the most important one first.
        """
        if self.style.collector_share == 0.0:
            return []
        by_line: dict[int, list[tuple[int, int]]] = defaultdict(list)
        meeting: Counter[int] = Counter()
        at_main: set[int] = set()
        # points on main roads and collectors, for each of the two directions
        taken: list[list[Point]] = [[], []]
        for edge, piece in edges.items():
            meeting.update(edge)
            if piece.kind == _SIDE:
                by_line[piece.line].append(edge)
            else:
                at_main.update(edge)
                family = self.lines[piece.line].family
                for f in (0, 1) if family < 0 else (family,):
                    taken[f].append(nodes[edge[0]])

        links: list[tuple[list[tuple[int, int]], int, bool]] = []
        middles: list[Point] = []
        for k, own in by_line.items():
            for chain in _chains(own):
                part: list[tuple[int, int]] = []
                path = _path(chain)
                for there, edge in zip(path[1:], chain, strict=True):
                    part.append(edge)
                    if there not in at_main and there != path[-1]:
                        continue
                    length = sum(math.dist(nodes[a], nodes[b]) for a, b in part)
                    ends = _ends(part)
                    crossed = {n for e in part for n in e} - at_main
                    joining = sum(meeting[n] - 2 for n in crossed if meeting[n] > 2)
                    is_long = length >= _COLLECTOR_M and joining >= 3
                    if is_long and at_main.intersection(ends):
                        links.append(
                            (part, self.lines[k].family, at_main.issuperset(ends))
                        )
                        middles.append(nodes[_path(part)[len(part) // 2]])
                    part = []
        if not links:
            return []
        spots = np.array(middles)
        families = np.array([family for _, family, _ in links])
        # one that connects two main roads is worth more than one that ends inside
        worth = np.array([1.0 if connects else 0.5 for *_, connects in links])
        away = np.full(len(links), math.inf)

        def _update(family: int, points: list[Point]) -> None:
            same = np.flatnonzero(families == family)
            for start in range(0, len(points), 200):  # in parts, to save memory
                some = np.array(points[start : start + 200])
                gaps = np.hypot(*(spots[same, None] - some[None]).transpose(2, 0, 1))
                away[same] = np.minimum(away[same], gaps.min(axis=1))

        for family in (0, 1):
            _update(family, taken[family])
        chosen = []
        room = self.style.collector_share * sum(
            self._urban_length(nodes, edge) for edge in edges
        )
        away = np.minimum(away, 10 * self.side)
        while room > 0.0:
            best = int(np.argmax(np.round(away * worth, 3)))
            if away[best] < _COLLECTOR_M / 2:
                break
            link, family, _ = links[best]
            chosen.append(link)
            room -= sum(self._urban_length(nodes, edge) for edge in link)
            _update(family, [nodes[i] for i in _path(link)])
        return chosen

    def _without_spare_collectors(
        self, nodes: list[Point], edges: _Edges, links: list[list[tuple[int, int]]]
    ) -> _Edges:
        """
        Turn the least important collectors into side streets, as there are fewer streets
        now, and those that do not lead to a main road anymore.
        """
        edges = dict(edges)
        lengths = {edge: self._urban_length(nodes, edge) for edge in edges}
        at_main = {n for e, p in edges.items() if p.kind == _MAIN for n in e}
        room = self.style.collector_share * sum(lengths.values())
        for link in links:
            if link[0] not in edges:  # in a part of the map without a connection
                continue
            length = sum(lengths[edge] for edge in link)
            if length <= room and at_main.intersection(_ends(link)):
                room -= length
            else:
                for edge in link:
                    edges[edge] = edges[edge]._replace(kind=_SIDE)
        return edges

    def _bent(self, a: Point, b: Point) -> list[Point]:
        """Give a straight side street a bend in the middle."""
        offset = self.rng.gauss(0.0, 1.0) * self.style.winding
        length = math.dist(a, b)
        # not so far that it could meet a street next to it
        most = min(0.25, 0.25 * self._spacing_at(a) / length)
        offset = min(most, max(-most, offset))
        if abs(offset) < 0.03 or length < 40.0:
            return [a, b]
        dx, dy = b[0] - a[0], b[1] - a[1]
        x, y = (a[0] + b[0]) / 2 - offset * dy, (a[1] + b[1]) / 2 + offset * dx
        middle = _rounded(x, y)
        return [a, middle, b] if self._contains(middle) else [a, b]

    def _demand(self, point: Point) -> float:
        """Relative number of requests per meter of street at a point."""
        style = self.style
        if not self._is_built_up(point):
            return 0.01
        away = math.dist(point, self.center) / style.center_radius_m
        return round(0.15 + math.exp(-away), 4)

    def _streets(
        self, nodes: list[Point], edges: _Edges
    ) -> tuple[list[Point], list[Street]]:
        """Combine the edges into streets from crossing to crossing."""
        style, rng = self.style, self.rng
        one_way = {
            k: rng.random() < style.one_way_share
            for k, line in enumerate(self.lines)
            if line.kind == _SIDE
        }

        def _road(edge: tuple[int, int]) -> tuple[RoadClass, float, bool]:
            """Kind of road, speed limit, and whether it is one-way."""
            piece = edges[edge]
            (x0, y0), (x1, y1) = nodes[edge[0]], nodes[edge[1]]
            middle = ((x0 + x1) / 2, (y0 + y1) / 2)
            if piece.kind == _MAIN:
                if self._is_built_up(middle):
                    return RoadClass.ARTERIAL, style.main_limit_km_h, False
                return RoadClass.COUNTRY_ROAD, style.country_limit_km_h, False
            if piece.kind == _COLLECTOR:
                return RoadClass.COLLECTOR, style.collector_limit_km_h, False
            is_one_way = one_way.get(piece.line, False)
            in_center = math.dist(middle, self.center) < style.center_radius_m
            road = RoadClass.LANE if style.has_lanes and in_center else RoadClass.STREET
            return road, style.street_limit_km_h, is_one_way

        roads = {edge: _road(edge) for edge in edges}
        chains = [
            part
            for chain in _chains(edges)
            for part in _split(chain, roads.__getitem__)
        ]
        number: dict[int, int] = {}
        crossings: list[Point] = []
        streets: list[Street] = []
        lines: list[int] = []  # the line of each street
        for chain in chains:
            lines.append(edges[chain[0]].line)
            path = _path(chain)
            road, limit, is_one_way = roads[chain[0]]
            if is_one_way and chain[0][0] != path[0]:
                path = path[::-1]
            points = [nodes[i] for i in path]
            if edges[chain[0]].kind != _MAIN:
                points = _without_straight_points(points)
                if len(points) == 2:
                    points = self._bent(*points)
            middle = points[len(points) // 2]
            demand = self._demand(middle)
            for node in (path[0], path[-1]):
                if node not in number:
                    number[node] = len(crossings)
                    crossings.append(nodes[node])
            streets.append(
                Street(
                    number[path[0]],
                    number[path[-1]],
                    limit,
                    road,
                    is_one_way,
                    demand,
                    tuple(points[1:-1]),
                )
            )
        streets = _mutually_reachable(len(crossings), streets)
        for kind, share in (
            (RoadClass.ARTERIAL, style.one_way_main_share),
            (RoadClass.COLLECTOR, style.one_way_collector_share),
        ):
            if share > 0.0:
                streets = self._with_one_way_roads(
                    crossings, streets, lines, kind, share
                )
        return crossings, streets

    def _with_one_way_roads(
        self,
        crossings: list[Point],
        streets: list[Street],
        lines: list[int],
        road: RoadClass,
        share: float,
    ) -> list[Street]:
        """
        Make some main roads or collectors one-way, each from one main road to another. As
        there is a way back from its end to its start, all places can still be reached.

        Args:
            crossings: Coordinates of the crossings.
            streets: All streets.
            lines: The line that each street belongs to.
            road: The kind of road to change.
            share: Share of the length of these roads.
        """
        streets = list(streets)
        lengths = [
            _length([crossings[s.start], *s.bends, crossings[s.end]]) for s in streets
        ]
        around: list[list[int]] = [[] for _ in crossings]
        by_line: dict[int, dict[tuple[int, int], int]] = defaultdict(dict)
        for i, s in enumerate(streets):
            around[s.start].append(i)
            around[s.end].append(i)
            if s.road == road:
                by_line[lines[i]][s.start, s.end] = i

        def _meets_main_road(node: int, line: int) -> bool:
            return any(
                streets[i].road == RoadClass.ARTERIAL and lines[i] != line
                for i in around[node]
            )

        parts: list[tuple[list[int], list[int]]] = []  # crossings and streets
        for line, own in by_line.items():
            for chain in _chains(own):
                path = _path(chain)
                first = 0
                for k in range(1, len(path)):
                    if _meets_main_road(path[k], line) or k == len(path) - 1:
                        part = [own[edge] for edge in chain[first:k]]
                        parts.append((path[first : k + 1], part))
                        first = k
        self.rng.shuffle(parts)
        room = share * sum(lengths[i] for _, part in parts for i in part)
        for path, part in parts:
            length = sum(lengths[i] for i in part)
            if length > room:
                continue
            if self.rng.random() < 0.5:
                path, part = path[::-1], part[::-1]
            if not _is_near(
                path[-1], path[0], 3.0 * length, streets, lengths, around, set(part)
            ):
                continue
            room -= length
            for start, i in zip(path, part, strict=False):
                s = streets[i]
                if s.start != start:
                    s = replace(s, start=s.end, end=s.start, bends=s.bends[::-1])
                streets[i] = replace(s, one_way=True)
        return streets

    # --- highway ---------------------------------------------------------------------

    def _with_highway(
        self, crossings: list[Point], streets: list[Street]
    ) -> tuple[list[Point], list[Street]]:
        """
        Add the highway: two one-way roads next to each other. It passes over or under all
        other roads. At a junction, two ramps connect each side of the highway with the
        road that it crosses. Traffic can turn at the edge of the map, which stands for
        the next junction beyond it.
        """
        style = self.style
        crossings = list(crossings)
        lines = [[crossings[s.start], *s.bends, crossings[s.end]] for s in streets]
        middle = _without_straight_points(self.highway)
        # traffic keeps right
        sides = [self._right_of(middle), self._right_of(middle[::-1])]
        # new crossings on the sides of the highway and on the roads: (distance, number)
        on_side: list[list[tuple[float, int]]] = [[], []]
        on_road: dict[int, list[tuple[float, int]]] = defaultdict(list)
        ramps: list[Street] = []
        junctions: list[Point] = []

        def _add(point: Point) -> int:
            crossings.append(point)
            return len(crossings) - 1

        def _ramp(start: int, end: int) -> Street:
            limit = style.ramp_limit_km_h
            return Street(start, end, limit, RoadClass.RAMP, one_way=True, demand=0.0)

        for point, i in self._meetings(middle, lines):
            if len(junctions) == 2 or not self._is_apart(point, junctions):
                continue
            plans = [_plan_ramps(point, side, lines[i], lines) for side in sides]
            if any(plan is None for plan in plans):
                continue
            junctions.append(point)
            for k, plan in enumerate(plans):
                assert plan is not None
                leave, enter, at_road = plan
                first, last = (_add(_at(sides[k], along)) for along in (leave, enter))
                on_side[k] += [(leave, first), (enter, last)]
                if at_road == 0.0:
                    node = streets[i].start
                elif at_road == _length(lines[i]):
                    node = streets[i].end
                else:
                    node = _add(_at(lines[i], at_road))
                    on_road[i].append((at_road, node))
                ramps += [_ramp(first, node), _ramp(node, last)]
        if not junctions:
            raise TownGenerationError("no space for a junction of the highway")

        result: list[Street] = []
        for i, s in enumerate(streets):
            result += _cut(s, lines[i], on_road[i]) if on_road[i] else [s]
        ends = [(_add(side[0]), _add(side[-1])) for side in sides]
        whole = Street(
            0, 1, style.highway_limit_km_h, RoadClass.HIGHWAY, one_way=True, demand=0.0
        )
        for k, side in enumerate(sides):
            road = replace(whole, start=ends[k][0], end=ends[k][1])
            result += _cut(road, side, on_side[k])
            result.append(replace(whole, start=ends[k][1], end=ends[1 - k][0]))
        return crossings, result + ramps

    def _right_of(self, points: list[Point]) -> list[Point]:
        """Return the line to the right of another one, for one side of a highway."""
        moved = []
        for k, (x, y) in enumerate(points):
            ux, uy = _heading(
                points[max(0, k - 1)], points[min(k + 1, len(points) - 1)]
            )
            x, y = x + _LANES_M * uy, y - _LANES_M * ux
            moved.append(
                _rounded(min(self.side, max(0.0, x)), min(self.side, max(0.0, y)))
            )
        return moved

    # --- land use --------------------------------------------------------------------

    def _with_land_uses(
        self, crossings: list[Point], streets: list[Street]
    ) -> list[Street]:
        """
        Give every block a land use, and with it the streets around: homes and shops in
        the center and along main roads, industry at the edge of the town, public
        buildings and parks everywhere, and farmland outside.
        """
        style, rng = self.style, self.rng
        blocks = find_blocks(crossings, streets, (0.0, 0.0, self.side, self.side))
        middles = [_middle(block.outline) for block in blocks]
        is_main = [
            any(streets[i].road == RoadClass.ARTERIAL for i, _ in block.sides)
            for block in blocks
        ]
        built_up = [self._is_built_up(middle) for middle in middles]
        shops = self._noise(500.0)  # shops along a main road come in stretches
        uses = []
        for middle, on_main_road, is_built_up in zip(
            middles, is_main, built_up, strict=True
        ):
            away = math.dist(middle, self.center) / style.center_radius_m
            trade = float(shops[self._index(middle)])
            use = LandUse.RESIDENTIAL
            if not is_built_up:
                use = LandUse.FARMLAND
            elif rng.random() < 0.04:
                use = LandUse.PUBLIC
            elif away < 0.5:
                # offices in the center of a grid city, homes above shops in an old one
                share = 0.25 if style.has_square else 0.7
                use = LandUse.COMMERCIAL if rng.random() < share else LandUse.MIXED
            elif on_main_road and trade > 0.4:
                use = LandUse.COMMERCIAL
            elif (on_main_road and trade > 0.1) or (away < 1.0 and rng.random() < 0.4):
                use = LandUse.MIXED
            uses.append(use)

        reach = 0.3 * (style.town_radius_m or self.side / 2)
        is_central = [
            min(math.dist(point, self.center) for point in block.outline) < reach
            for block in blocks
        ]
        for use, places in (
            (LandUse.OPEN_SPACE, self.parks),
            (LandUse.INDUSTRIAL, self.industry),
        ):
            for spot, radius in places:
                for k, middle in enumerate(middles):
                    if use == LandUse.INDUSTRIAL and is_central[k]:
                        continue
                    if built_up[k] and math.dist(middle, spot) < radius:
                        uses[k] = use
        at_main_road = [
            k
            for k in range(len(blocks))
            if is_main[k] and built_up[k] and not is_central[k]
        ]
        if not at_main_road:
            raise TownGenerationError("no blocks for industry at a main road")
        for spot, _ in self.industry:  # its plots can be larger than the radius
            nearest = min(at_main_road, key=lambda k: math.dist(middles[k], spot))
            uses[nearest] = LandUse.INDUSTRIAL

        left: dict[int, LandUse] = {}
        right: dict[int, LandUse] = {}
        for block, use in zip(blocks, uses, strict=True):
            for i, is_left in block.sides:
                (left if is_left else right)[i] = use
        return [
            replace(s, left=left.get(i), right=right.get(i))
            for i, s in enumerate(streets)
        ]


# --- helpers for lines -------------------------------------------------------------------


def _length(line: list[Point]) -> float:
    """Return the length of a line."""
    return sum(itertools.starmap(math.dist, itertools.pairwise(line)))


def _at(line: list[Point], along: float) -> Point:
    """Return the point at a distance from the start of a line."""
    for a, b in itertools.pairwise(line):
        length = math.dist(a, b)
        if along <= length:
            t = along / length
            return _rounded(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
        along -= length
    return line[-1]


def _cut(
    street: Street, line: list[Point], at: list[tuple[float, int]]
) -> list[Street]:
    """Split a street at new crossings, given as (distance from its start, number)."""
    away = list(
        itertools.accumulate(
            itertools.starmap(math.dist, itertools.pairwise(line)), initial=0.0
        )
    )
    stops = [(0.0, street.start), *sorted(at), (away[-1], street.end)]
    return [
        replace(
            street,
            start=start,
            end=end,
            bends=tuple(
                p for p, d in zip(line, away, strict=True) if first + 1 < d < last - 1
            ),
        )
        for (first, start), (last, end) in itertools.pairwise(stops)
    ]


def _plan_ramps(
    junction: Point, side: list[Point], road: list[Point], lines: list[list[Point]]
) -> tuple[float, float, float] | None:
    """
    Plan the two ramps between one side of a highway and a road that it crosses. Both are
    to the right of the highway.

    Args:
        junction: Where both roads cross. They can cross again somewhere else.
        side: The side of the highway, in the direction of travel.
        road: The road.
        lines: All roads, which the ramps must not cross.

    Returns:
        Where the first ramp leaves the highway, where the second one joins it, and where
        both meet the road, as distances from the start of each line. None if there is no
        space.
    """
    # distance to the junction, positions along both lines, directions of both lines
    met: list[tuple[float, float, float, Point, Point]] = []
    before_side = 0.0
    for a, b in itertools.pairwise(side):
        before_road = 0.0
        for c, d in itertools.pairwise(road):
            if (point := _intersection(a, b, c, d)) is not None:
                along = (
                    before_side + math.dist(a, point),
                    before_road + math.dist(c, point),
                )
                away = math.dist(junction, point)
                met.append((away, *along, _heading(a, b), _heading(c, d)))
            before_road += math.dist(c, d)
        before_side += math.dist(a, b)
    if not met:
        return None
    _, along_side, along_road, (ux, uy), (vx, vy) = min(met)
    leads_right = uy * vx - ux * vy > 0.0
    room = _length(road) - along_road if leads_right else along_road
    if room > _RAMP_ON_ROAD_M + 2 * _MERGE_M:
        reach = _RAMP_ON_ROAD_M if leads_right else -_RAMP_ON_ROAD_M
        at_road = along_road + reach
    elif room > _RAMP_ON_ROAD_M / 2:  # the ramps meet the next crossing instead
        at_road = _length(road) if leads_right else 0.0
    else:
        return None
    leave, enter = along_side - _RAMP_ON_HIGHWAY_M, along_side + _RAMP_ON_HIGHWAY_M
    if leave <= 0.0 or enter >= _length(side):
        return None
    x, y = _at(road, at_road)
    for start in (_at(side, leave), _at(side, enter)):
        # without the last 10 cm, where the ramp meets the road
        ux, uy = _heading(start, (x, y))
        end = x - 0.1 * ux, y - 0.1 * uy
        for line in [*lines, side]:
            for a, b in itertools.pairwise(line):
                at = _intersection(start, end, a, b)
                # the ramp starts at the side of the highway
                if at and (line is not side or math.dist(at, start) > 1.0):
                    return None
    return leave, enter, at_road


def _middle(outline: list[Point]) -> Point:
    """Return the center of gravity of a polygon."""
    x0, y0 = outline[0]
    area = x = y = 0.0
    for (ax, ay), (bx, by) in itertools.pairwise([*outline, outline[0]]):
        part = (ax - x0) * (by - y0) - (bx - x0) * (ay - y0)
        area += part
        x += part * (ax + bx - 2 * x0)
        y += part * (ay + by - 2 * y0)
    return _rounded(x0 + x / (3 * area), y0 + y / (3 * area))


# --- helpers for graphs, given as edges between numbered nodes ---------------------------


class _Groups:
    """Groups of connected nodes."""

    def __init__(self) -> None:
        self._parent: dict[int, int] = {}

    def of(self, node: int) -> int:
        """Return the node that represents the group."""
        root = node
        while self._parent.setdefault(root, root) != root:
            root = self._parent[root]
        while self._parent[node] != root:
            self._parent[node], node = root, self._parent[node]
        return root

    def join(self, a: int, b: int) -> bool:
        """Join the groups of two nodes. Returns whether they were separate."""
        a, b = self.of(a), self.of(b)
        self._parent[a] = b
        return a != b


def _neighbors(edges: Iterable[tuple[int, int]]) -> dict[int, list[tuple[int, int]]]:
    """Return the edges at each node."""
    around: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for edge in edges:
        for node in edge:
            around[node].append(edge)
    return around


def _chains(edges: Iterable[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """
    Combine edges into chains from crossing to crossing. Nodes with two edges are bends.
    A ring without a crossing is split into two chains.
    """
    edges = list(edges)
    around = _neighbors(edges)
    seen: set[tuple[int, int]] = set()
    chains = []

    def _follow(node: int, edge: tuple[int, int]) -> list[tuple[int, int]]:
        chain = [edge]
        seen.add(edge)
        node = sum(edge) - node
        while len(around[node]) == 2:
            ahead = [e for e in around[node] if e not in seen]
            if not ahead:
                break
            chain.append(ahead[0])
            seen.add(ahead[0])
            node = sum(ahead[0]) - node
        return chain

    for node, at in around.items():
        if len(at) != 2:
            chains += [_follow(node, edge) for edge in at if edge not in seen]
    for edge in edges:
        if edge not in seen:
            chains.append(_follow(edge[0], edge))
    result = []
    for chain in chains:
        first, last = _ends(chain)
        if first == last and len(chain) > 1:
            half = len(chain) // 2
            result += [chain[:half], chain[half:]]
        else:
            result.append(chain)
    return result


def _path(chain: list[tuple[int, int]]) -> list[int]:
    """Return the nodes along a chain."""
    if len(chain) == 1:
        return list(chain[0])
    shared = set(chain[0]) & set(chain[1])
    path = [sum(chain[0]) - min(shared)]
    for edge in chain:
        path.append(sum(edge) - path[-1])
    return path


def _ends(chain: list[tuple[int, int]]) -> tuple[int, int]:
    """Return the first and last node of a chain."""
    path = _path(chain)
    return path[0], path[-1]


def _split(
    chain: list[tuple[int, int]],
    find_road: Callable[[tuple[int, int]], tuple[RoadClass, float, bool]],
) -> list[list[tuple[int, int]]]:
    """Split a chain where the kind of road or the direction of a one-way changes."""
    path = _path(chain)
    parts: list[list[tuple[int, int]]] = []
    before = None
    for here, edge in zip(path, chain, strict=False):
        road = find_road(edge)
        key = (road, edge[0] == here if road[2] else None)
        if key != before:
            parts.append([])
        parts[-1].append(edge)
        before = key
    return parts


def _without_straight_points(
    points: list[Point], keep: Iterable[Point] = ()
) -> list[Point]:
    """
    Drop points that are less than 1.5 m away from a straight line, except for those to
    keep, where lines meet: without them, the lines could miss each other.
    """
    fixed = set(keep)
    kept = [points[0]]
    start = 0
    for end in range(2, len(points)):
        a, b = points[start], points[end]
        length = math.dist(a, b)
        if (
            points[end - 1] in fixed
            or length > 400.0
            or any(
                abs((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))
                > 1.5 * length
                for p in points[start + 1 : end]
            )
        ):
            start = end - 1
            kept.append(points[start])
    return [*kept, points[-1]]


def _intersection(a: Point, b: Point, c: Point, d: Point) -> Point | None:
    """Return where the lines from a to b and from c to d cross, if they do."""
    rx, ry, qx, qy = b[0] - a[0], b[1] - a[1], d[0] - c[0], d[1] - c[1]
    cross = rx * qy - ry * qx
    if abs(cross) < 1.0e-9:
        return None
    wx, wy = c[0] - a[0], c[1] - a[1]
    t, u = (wx * qy - wy * qx) / cross, (wx * ry - wy * rx) / cross
    if not (0.0 <= t <= 1.0 and 0.0 <= u <= 1.0):
        return None
    return _rounded(a[0] + t * rx, a[1] + t * ry)


def _until(line: list[Point], roads: list[list[Point]]) -> list[Point]:
    """
    Return the first part of a line, up to the first road that it crosses. If it crosses
    none, its last point is replaced by the closest point of a road.
    """
    for k, (a, b) in enumerate(itertools.pairwise(line)):
        hits = [
            hit
            for road in roads
            for c, d in itertools.pairwise(road)
            if (hit := _intersection(a, b, c, d)) is not None
        ]
        if hits:
            return [*line[: k + 1], min(hits, key=lambda hit: math.dist(a, hit))]
    before = line[-2]
    closest = min(
        (point for road in roads for point in road),
        key=lambda point: math.dist(before, point),
    )
    return [*line[:-1], closest]


def _is_near(
    origin: int,
    destination: int,
    reach: float,
    streets: list[Street],
    lengths: list[float],
    around: list[list[int]],
    closed: set[int],
) -> bool:
    """
    Whether there is a legal way between two crossings that is not longer than a limit.

    Args:
        origin: Where the way starts.
        destination: Where it ends.
        reach: The limit (m).
        streets: All streets.
        lengths: Length (m) of each street.
        around: The streets at each crossing.
        closed: Streets that must not be used.
    """
    best = {origin: 0.0}
    queue = [(0.0, origin)]
    while queue:
        away, node = heapq.heappop(queue)
        if node == destination:
            return True
        if away > best[node]:
            continue
        for i in around[node]:
            s = streets[i]
            if i in closed or (s.one_way and s.start != node):
                continue
            there = s.start + s.end - node
            total = away + lengths[i]
            if total <= reach and total < best.get(there, math.inf):
                best[there] = total
                heapq.heappush(queue, (total, there))
    return False


def _mutually_reachable(nr_crossings: int, streets: list[Street]) -> list[Street]:
    """
    Open one-way streets in both directions where they would keep a part of the map from
    being reached or left.
    """
    ahead: list[list[int]] = [[] for _ in range(nr_crossings)]
    back: list[list[int]] = [[] for _ in range(nr_crossings)]
    for s in streets:
        for a, b in [(s.start, s.end)] + [(s.end, s.start)] * (not s.one_way):
            ahead[a].append(b)
            back[b].append(a)
    # Kosaraju's algorithm: groups of crossings that can reach each other
    order: list[int] = []
    seen = [False] * nr_crossings
    for root in range(nr_crossings):
        if seen[root]:
            continue
        seen[root] = True
        stack = [(root, iter(ahead[root]))]
        while stack:
            node, targets = stack[-1]
            for target in targets:
                if not seen[target]:
                    seen[target] = True
                    stack.append((target, iter(ahead[target])))
                    break
            else:
                order.append(node)
                stack.pop()
    group = [-1] * nr_crossings
    for root in reversed(order):
        if group[root] < 0:
            group[root] = root
            todo = [root]
            while todo:
                for target in back[todo.pop()]:
                    if group[target] < 0:
                        group[target] = root
                        todo.append(target)
    return [
        replace(s, one_way=False) if s.one_way and group[s.start] != group[s.end] else s
        for s in streets
    ]
