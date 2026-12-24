"""
Procedural street maps: a large grid city, an old European town, and a small town.

The two grown towns follow the same steps: main roads are laid out first, crossings are
scattered around them (closer together near the center), neighboring crossings are
joined, and some of these streets are removed again.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable
from enum import StrEnum
from functools import partial

import numpy as np
from matplotlib.tri import Triangulation

from .core import Validator
from .streets import Point, RoadClass, Street, StreetMap


class StreetPreset(StrEnum):
    """Kind of town to generate a street map for."""

    GRID_CITY = "grid_city"  # large planned city: rectangular blocks, one-way streets
    OLD_TOWN = "old_town"  # grown European city: dense center, ring and radial roads
    SMALL_TOWN = "small_town"  # small town and villages, joined by country roads


# grid city: block size, and the distance between arterials, in meters
_BLOCK_M = (250.0, 125.0)
_ARTERIAL_SPACING_M = 1_000.0
_PARK_SHARE = 0.04  # share of the areas between arterials without any streets

# share of the streets removed from grown towns, without cutting anything off
_REMOVED_SHARE = 0.25

_Line = tuple[list[Point], Callable[[Point], RoadClass]]
_Streets = tuple[list[Point], list[Street]]


def sample_street_map(
    preset: StreetPreset | str,
    extent_m: float,
    rng: random.Random,
    origin: Point = (0.0, 0.0),
) -> StreetMap:
    """
    Sample a random street map.

    Args:
        preset: Kind of town.
        extent_m: Side length of the square area, in meters. At least 5 km.
        rng: Source of randomness. The same state gives the same map.
        origin: Coordinates of the lower left corner of the area, in meters.

    Returns:
        StreetMap: The street map.
    """
    Validator.is_less_equal("5000.0", 5_000.0, "extent_m", extent_m)
    sample = {
        StreetPreset.GRID_CITY: _sample_grid_city,
        StreetPreset.OLD_TOWN: _sample_old_town,
        StreetPreset.SMALL_TOWN: _sample_small_town,
    }[StreetPreset(preset)]
    crossings, streets = sample(extent_m, rng)
    return StreetMap([(x + origin[0], y + origin[1]) for x, y in crossings], streets)


def _sample_grid_city(extent_m: float, rng: random.Random) -> _Streets:
    """
    Two-way arterials every kilometer, and one-way streets in alternating directions in
    between. A few areas between arterials are parks.
    """
    nr_areas = round(extent_m / _ARTERIAL_SPACING_M)
    per_area = [round(_ARTERIAL_SPACING_M / size) for size in _BLOCK_M]
    nx, ny = (nr_areas * n for n in per_area)
    parks = {
        area
        for area in itertools.product(range(nr_areas), repeat=2)
        if rng.random() < _PARK_SHARE
    }

    def crossing(i: int, j: int) -> int:
        return i * (ny + 1) + j

    streets: list[Street] = []

    def add_line(cells: list[tuple[int, int]], line: int, arterial: bool) -> None:
        """Add one street along the whole city, cell by cell."""
        for beg, end in itertools.pairwise(cells):
            area = (
                min(beg[0], end[0]) // per_area[0],
                min(beg[1], end[1]) // per_area[1],
            )
            if arterial:
                streets.append(
                    Street(crossing(*beg), crossing(*end), RoadClass.ARTERIAL)
                )
            elif area not in parks:
                a, b = (beg, end) if line % 2 else (end, beg)
                streets.append(
                    Street(crossing(*a), crossing(*b), RoadClass.STREET, one_way=True)
                )

    for i in range(nx + 1):
        add_line([(i, j) for j in range(ny + 1)], i, i % per_area[0] == 0)
    for j in range(ny + 1):
        add_line([(i, j) for i in range(nx + 1)], j, j % per_area[1] == 0)
    crossings = [
        (i * extent_m / nx, j * extent_m / ny)
        for i in range(nx + 1)
        for j in range(ny + 1)
    ]
    return _drop_unused_crossings(crossings, streets)


def _sample_old_town(extent_m: float, rng: random.Random) -> _Streets:
    """
    A dense center with narrow lanes, surrounded by two ring roads. Radial roads lead
    from the inner ring to the edge of the map.
    """
    center = _near_center(extent_m, rng)
    rings = [_sample_ring(radius, rng) for radius in (900.0, 2_700.0)]
    nr_radials = rng.randint(6, 8)
    turn = rng.uniform(0.0, 2.0 * math.pi)
    radials = [
        _sample_bend(
            turn + (k + rng.uniform(-0.2, 0.2)) * 2.0 * math.pi / nr_radials, rng
        )
        for k in range(nr_radials)
    ]

    def spacing(p: Point) -> float:
        return min(110.0 + 0.1 * max(0.0, math.dist(p, center) - 900.0), 500.0)

    lines: list[_Line] = []

    def add_road(curve: Callable[[float], Point], stops: list[float]) -> None:
        """Add a main road that meets others at the given positions along its curve."""
        for beg, end in itertools.pairwise(stops):
            points = _subdivide(curve, beg, end, spacing)
            lines.append((points, lambda _: RoadClass.ARTERIAL))

    # each radial crosses both rings on its way to the edge of the map
    joints: list[list[float]] = [[], []]
    for bend in radials:
        radii = []
        for ring, angles in zip(rings, joints, strict=True):
            radius = 1_000.0
            for _ in range(30):
                radius = ring(bend(radius))
            radii.append(radius)
            angles.append(bend(radius) % (2.0 * math.pi))
        radii.append(_radius_at_edge(center, bend, extent_m))
        add_road(partial(_point_on_radial, center, bend), radii)
    for ring, angles in zip(rings, joints, strict=True):
        angles.sort()
        add_road(
            partial(_point_on_ring, center, ring), [*angles, angles[0] + 2.0 * math.pi]
        )

    def minor(p: Point) -> RoadClass:
        inner = rings[0](math.atan2(p[1] - center[1], p[0] - center[0]))
        return RoadClass.LANE if math.dist(p, center) < inner else RoadClass.STREET

    return _grow_town(extent_m, lines, spacing, minor, rng)


def _sample_small_town(extent_m: float, rng: random.Random) -> _Streets:
    """
    A town where two main roads meet, and a few villages. The main roads are highways
    outside the town; country roads join everything else.
    """
    center = _near_center(extent_m, rng)
    places = [(center, 1_400.0)]
    nr_villages = max(2, round((extent_m / 5_000.0) ** 2))
    for _ in range(1_000):
        if len(places) > nr_villages:
            break
        p = (rng.uniform(0.1, 0.9) * extent_m, rng.uniform(0.1, 0.9) * extent_m)
        if all(math.dist(p, q) > radius + 1_600.0 for q, radius in places):
            places.append((p, 350.0))

    def outside(p: Point) -> float:
        """Distance (m) to the nearest settlement, or 0 inside of one."""
        return max(0.0, min(math.dist(p, q) - radius for q, radius in places))

    def spacing(p: Point) -> float:
        return min(130.0 + 0.35 * outside(p), 900.0)

    def main_road(p: Point) -> RoadClass:
        return RoadClass.HIGHWAY if outside(p) > 0.0 else RoadClass.ARTERIAL

    turn = rng.uniform(0.0, 2.0 * math.pi)
    lines: list[_Line] = []
    for k in range(4):
        bend = _sample_bend(turn + (k + rng.uniform(-0.15, 0.15)) * math.pi / 2.0, rng)
        curve = partial(_point_on_radial, center, bend)
        end = _radius_at_edge(center, bend, extent_m)
        lines.append((_subdivide(curve, 0.0, end, spacing), main_road))
    return _grow_town(
        extent_m,
        lines,
        spacing,
        lambda p: RoadClass.COUNTRY_ROAD if outside(p) > 0.0 else RoadClass.STREET,
        rng,
    )


def _near_center(extent_m: float, rng: random.Random) -> Point:
    """Sample a point near the center of the map."""
    return (
        rng.uniform(0.45, 0.55) * extent_m,
        rng.uniform(0.45, 0.55) * extent_m,
    )


def _sample_ring(radius: float, rng: random.Random) -> Callable[[float], float]:
    """Sample a closed, slightly uneven ring: its radius (m) for a given angle."""
    waves = [
        (n, rng.uniform(0.0, 0.05), rng.uniform(0.0, 2.0 * math.pi)) for n in (1, 2, 3)
    ]
    return lambda angle: (
        radius
        * (1.0 + sum(size * math.sin(n * angle + shift) for n, size, shift in waves))
    )


def _sample_bend(angle: float, rng: random.Random) -> Callable[[float], float]:
    """
    Sample a road from the center outwards: its angle at a given distance (m). It swings
    from side to side by 200 to 500 m.
    """
    swing, shift = rng.uniform(200.0, 500.0), rng.uniform(0.0, 2.0 * math.pi)
    length = rng.uniform(6_000.0, 10_000.0)
    return lambda r: (
        angle + swing / max(r, 3_000.0) * math.sin(2.0 * math.pi * r / length + shift)
    )


def _point_on_radial(
    center: Point, bend: Callable[[float], float], radius: float
) -> Point:
    """Point of a radial road at a given distance (m) from the center."""
    angle = bend(radius)
    return (
        center[0] + radius * math.cos(angle),
        center[1] + radius * math.sin(angle),
    )


def _point_on_ring(
    center: Point, ring: Callable[[float], float], angle: float
) -> Point:
    """Point of a ring road at a given angle."""
    radius = ring(angle)
    return (
        center[0] + radius * math.cos(angle),
        center[1] + radius * math.sin(angle),
    )


def _radius_at_edge(
    center: Point, bend: Callable[[float], float], extent_m: float
) -> float:
    """Distance (m) from the center at which a road reaches the edge of the map."""
    radius = 0.0
    while True:
        x, y = _point_on_radial(center, bend, radius + 10.0)
        if not (0.0 <= x <= extent_m and 0.0 <= y <= extent_m):
            return radius
        radius += 10.0


def _subdivide(
    curve: Callable[[float], Point],
    beg: float,
    end: float,
    spacing: Callable[[Point], float],
) -> list[Point]:
    """Place points along a curve, about as far apart as other crossings there."""
    steps = np.linspace(beg, end, 400)
    points = [curve(float(t)) for t in steps]
    # number of streets needed up to each step
    needed = np.cumsum(
        [0.0, *(math.dist(p, q) / spacing(p) for p, q in itertools.pairwise(points))]
    )
    nr = max(1, round(float(needed[-1])))
    at = np.interp(np.linspace(0.0, needed[-1], nr + 1), needed, steps)
    return [curve(float(t)) for t in at]


def _grow_town(
    extent_m: float,
    lines: list[_Line],
    spacing: Callable[[Point], float],
    minor: Callable[[Point], RoadClass],
    rng: random.Random,
) -> _Streets:
    """
    Fill the area around the main roads with minor streets.

    Args:
        extent_m: Side length of the area.
        lines: Main roads: their points, and the kind of road at a given point.
        spacing: Typical distance (m) between crossings at a given point.
        minor: Kind of minor street at a given point.
        rng: Source of randomness.
    """
    crossings: list[Point] = []
    index: dict[tuple[int, int], int] = {}
    roads: dict[tuple[int, int], RoadClass] = {}
    for points, road in lines:
        on_line = []
        for p in points:
            key = (round(p[0]), round(p[1]))  # lines share their end points
            if key not in index:
                index[key] = len(crossings)
                crossings.append(p)
            on_line.append(index[key])
        for i, j in itertools.pairwise(on_line):
            roads[min(i, j), max(i, j)] = road(_middle(crossings[i], crossings[j]))
    crossings = _scatter(crossings, extent_m, spacing, rng)

    joined = _neighbors(crossings)
    tree = _spanning_tree(crossings, joined, set(roads))
    for i, j in sorted(joined - set(roads)):
        if (i, j) in tree or rng.random() >= _REMOVED_SHARE:
            roads[i, j] = minor(_middle(crossings[i], crossings[j]))
    return crossings, [Street(i, j, road) for (i, j), road in roads.items()]


def _middle(p: Point, q: Point) -> Point:
    return (p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0


def _scatter(
    fixed: list[Point],
    extent_m: float,
    spacing: Callable[[Point], float],
    rng: random.Random,
) -> list[Point]:
    """Add random points until the area is full, keeping their typical distance."""
    points = np.array(fixed)
    nr = len(fixed)
    misses = 0
    closest = min(spacing(p) for p in fixed)
    while misses < 300:
        p = (rng.uniform(0.0, extent_m), rng.uniform(0.0, extent_m))
        gap = spacing(p)
        if rng.random() > (closest / gap) ** 2:
            continue  # sparse areas need fewer trials
        offset = points[:nr] - p
        if (offset * offset).sum(1).min() < (0.8 * gap) ** 2:
            misses += 1
            continue
        misses = 0
        if nr == len(points):
            points = np.concatenate([points, np.empty_like(points)])
        points[nr] = p
        nr += 1
    return [(float(x), float(y)) for x, y in points[:nr]]


def _neighbors(points: list[Point]) -> set[tuple[int, int]]:
    """
    Join neighboring points (Gabriel graph): two points are joined if no other point lies
    in the circle between them. The streets never cross and connect all points.
    """
    xy = np.array(points)
    joined: dict[tuple[int, int], bool] = {}
    for triangle in Triangulation(xy[:, 0], xy[:, 1]).triangles:
        for a in range(3):
            i, j, k = (int(triangle[(a + b) % 3]) for b in range(3))
            free = float(np.dot(xy[i] - xy[k], xy[j] - xy[k])) >= 0.0
            key = (min(i, j), max(i, j))
            joined[key] = joined.get(key, True) and free
    return {key for key, free in joined.items() if free}


def _spanning_tree(
    points: list[Point], joined: set[tuple[int, int]], first: set[tuple[int, int]]
) -> set[tuple[int, int]]:
    """Return the shortest streets that connect all points, given the first ones."""
    parent = list(range(len(points)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tree: set[tuple[int, int]] = set()
    for i, j in sorted(first) + sorted(
        joined, key=lambda e: (math.dist(points[e[0]], points[e[1]]), e)
    ):
        a, b = root(i), root(j)
        if a != b:
            parent[a] = b
            tree.add((i, j))
    return tree


def _drop_unused_crossings(crossings: list[Point], streets: list[Street]) -> _Streets:
    """Remove the crossings that no street leads to."""
    used = sorted({i for s in streets for i in (s.start, s.end)})
    new = {old: k for k, old in enumerate(used)}
    return (
        [crossings[i] for i in used],
        [Street(new[s.start], new[s.end], s.road, s.one_way) for s in streets],
    )
