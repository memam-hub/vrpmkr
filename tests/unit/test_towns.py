"""Unit tests: generated towns."""

import csv
import itertools
import json
import math
import os
import random
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import STYLES, town_map

from vrpmkr import (
    DrivingCycle,
    LandUse,
    RoadClass,
    StreetMap,
    TownGenerationError,
    TownStyle,
)
from vrpmkr.driving_cycles import DrivingProfile
from vrpmkr.towns import _MAIN, _intersection, _Piece, _Town

DATA = Path(__file__).parents[1] / "data"
# Real places to compare with: their file, names (None = those of the style), and the side
# (m) of the square in which they were measured
REAL_PLACES = {
    "grid_city": (
        "street_measures.csv",
        {"Calgary", "Chicago (west side)", "Denver", "Detroit", "Edmonton"},
        9_000.0,
    ),
    "old_town": ("reference_cities.csv", None, 10_000.0),
    "small_town": (
        "street_measures.csv",
        {"Dinkelsbuehl", "Freudenstadt", "Ludlow", "Marienberg", "Noerdlingen"}
        | {"Rothenburg ob der Tauber", "Trim"},
        1_600.0,
    ),
}
# Smallest and largest value of these places, and for the first two also of the whole cities
# in Boeing (2019). The lengths of the small town are missing: this test covers the villages
# too, where streets are longer than in the town. The grid city is straighter than in
# reality (1.01).
TARGETS = {
    "grid_city": {
        "streets_per_node": (3.21, 3.55),
        "dead_ends": (0.048, 0.108),
        "four_way": (0.33, 0.57),
        # both are known to be too small, see the limitations in ARCHITECTURE.md
        "median_length": (90.0, 118.0),
        "circuity": (1.0, 1.05),
        "grid_order": (0.53, 0.96),
    },
    "old_town": {
        "streets_per_node": (2.8, 3.25),
        "dead_ends": (0.05, 0.16),
        "four_way": (0.15, 0.30),
        "median_length": (72.0, 108.0),
        "grid_order": (0.0, 0.08),
        "circuity": (1.02, 1.07),
    },
    "small_town": {
        "streets_per_node": (2.28, 3.0),
        "dead_ends": (0.15, 0.40),
        "four_way": (0.05, 0.28),
    },
}


def crossing_density(town: StreetMap, style: TownStyle, square_m: float) -> float:
    """Crossings per km2 in a square in the middle of the map."""
    degree = Counter(node for s in town.streets for node in (s.start, s.end))
    inside = sum(
        max(abs(v - style.side_m / 2) for v in town.crossings[node]) <= square_m / 2
        for node, count in degree.items()
        if count >= 3
    )
    return inside / (square_m / 1000.0) ** 2


def reference_densities(name: str) -> tuple[float, float]:
    """Smallest and largest number of crossings per km2 of the real places."""
    file_name, places, side_m = REAL_PLACES[name]
    with (DATA / file_name).open(newline="", encoding="utf-8") as file:
        found = [
            float(row["crossings_per_km2"])
            for row in csv.DictReader(file)
            if float(row["side_m"]) == side_m
            and (row["name"] in places if places else row["style"] == name)
        ]
    assert len(found) == {"grid_city": 5, "old_town": 4, "small_town": 7}[name]
    return min(found), max(found)


def leaves_map(town: StreetMap, node: int) -> bool:
    """Whether a street that ends at a crossing leads beyond the map."""
    x, y = town.crossings[node]
    return min(x, y, town.side_m - x, town.side_m - y) <= 45.0


def statistics_of(town: StreetMap) -> dict[str, float]:
    """
    Indicators of Boeing (2019) for the streets in towns and villages: on the undirected
    graph of crossings and dead ends, without places where only the kind of road changes,
    and without those where a street leaves the map.
    """
    around = defaultdict(list)
    for i, s in enumerate(town.streets):
        around[s.start].append(i)
        around[s.end].append(i)
    nodes = {node for node, at in around.items() if len(at) != 2}
    streets, seen = [], set()
    for node in nodes:
        for i in around[node]:
            if i in seen:
                continue
            here, length = node, 0.0
            while True:
                seen.add(i)
                length += float(town.lengths[i])
                here = town.streets[i].start + town.streets[i].end - here
                if here in nodes:
                    break
                i = next(j for j in around[here] if j != i)
            streets.append((node, here, length))
    outside = (RoadClass.COUNTRY_ROAD, RoadClass.HIGHWAY, RoadClass.RAMP)
    inside = {
        node
        for node in nodes
        if any(town.streets[i].road not in outside for i in around[node])
    }
    streets = [s for s in streets if s[0] in inside or s[1] in inside]
    degree = [
        len(around[node])
        for node in inside
        if len(around[node]) > 1 or not leaves_map(town, node)
    ]
    directions, direct = [0] * 36, 0.0
    for a, b, _ in streets:
        if a != b:
            (x0, y0), (x1, y1) = town.crossings[a], town.crossings[b]
            direct += math.dist((x0, y0), (x1, y1))
            angle = math.degrees(math.atan2(x1 - x0, y1 - y0))
            for heading in (angle, angle + 180.0):
                directions[int(((heading + 5.0) % 360.0) // 10.0) % 36] += 1
    shares = [n / sum(directions) for n in directions if n]
    entropy = -sum(share * math.log(share) for share in shares)
    grid, most = math.log(4), math.log(36)
    return {
        "streets_per_node": statistics.mean(degree),
        "dead_ends": degree.count(1) / len(degree),
        "four_way": degree.count(4) / len(degree),
        "median_length": statistics.median(length for *_, length in streets),
        "grid_order": 1.0 - ((entropy - grid) / (most - grid)) ** 2,
        "circuity": sum(length for *_, length in streets) / direct,
    }


def loose_main_roads(town: StreetMap, side_m: float) -> list[tuple[float, float]]:
    """Places where a main road ends, but neither at another one nor at the map edge."""
    through = (RoadClass.ARTERIAL, RoadClass.COUNTRY_ROAD, RoadClass.HIGHWAY)
    degree = Counter(
        node for s in town.streets if s.road in through for node in (s.start, s.end)
    )
    ends = [town.crossings[node] for node, count in degree.items() if count == 1]
    return [(x, y) for x, y in ends if min(x, y, side_m - x, side_m - y) > 45.0]


@pytest.fixture(scope="module", params=list(STYLES))
def example(request) -> tuple[str, TownStyle, StreetMap]:
    return request.param, STYLES[request.param], town_map(request.param)


@pytest.mark.unit
class TestMaps:
    def test_map_looks_like_the_reference_cities(self, example) -> None:
        name, _, town = example
        found = statistics_of(town)
        for indicator, (low, high) in TARGETS[name].items():
            if indicator != "grid_order":  # varies a lot between maps
                assert low * 0.97 <= found[indicator] <= high * 1.03, indicator

    def test_density_is_that_of_the_reference_cities(self, example) -> None:
        name, style, town = example
        low, high = reference_densities(name)
        assert (
            0.85 * low
            <= crossing_density(town, style, REAL_PLACES[name][2])
            <= 1.15 * high
        )

    def test_parks_have_no_side_streets(self, example) -> None:
        """Only main roads cross a park, and streets end at its border."""
        _, _, town = example
        side = [
            length
            for length, s in zip(town.lengths, town.streets)
            if s.road in (RoadClass.STREET, RoadClass.LANE)
            and s.left == s.right == LandUse.OPEN_SPACE
        ]
        assert sum(side) < 0.01 * town.lengths.sum()

    def test_main_roads_do_not_stop_abruptly(self, example) -> None:
        _, style, town = example
        assert loose_main_roads(town, style.side_m) == []

    def test_map_has_the_requested_size(self, example) -> None:
        _, style, town = example
        points = [p for i in range(len(town.streets)) for p in town.line(i)]
        assert all(0.0 <= v <= style.side_m for p in points for v in p)
        assert town.side_m == pytest.approx(style.side_m, rel=0.02)

    def test_map_survives_a_round_trip(self, example) -> None:
        _, _, town = example
        assert StreetMap.from_dict(json.loads(json.dumps(town.to_dict()))) == town

    def test_origin_recreates_the_map(self, example) -> None:
        _, _, town = example
        style = TownStyle.from_dict(json.loads(json.dumps(town.origin["style"])))
        assert style.make_map(town.origin["seed"]) == town


@pytest.mark.unit
class TestSmallTown:
    @pytest.fixture
    def town(self) -> StreetMap:
        return town_map("small_town")

    def test_almost_all_demand_is_in_towns_and_villages(self, town) -> None:
        country = [s.road == RoadClass.COUNTRY_ROAD for s in town.streets]
        assert town.demand[country].sum() < 0.05 * town.demand.sum()

    def test_map_is_large_enough_for_long_trips(self) -> None:
        """Two villages are far apart, otherwise long rides are impossible."""
        for seed in range(20):
            town = town_map("small_town", seed)
            is_main = [s.road == RoadClass.ARTERIAL for s in town.streets]
            spots = town.middles[is_main]
            gaps = [math.dist(a, b) for a in spots[::3] for b in spots[::3]]
            assert max(gaps) > 0.6 * town.side_m, seed

    def test_no_side_street_crosses_the_countryside(self) -> None:
        """Country roads between villages stay country roads and end at others."""
        for seed in (4, 8, 11, 20):
            town = town_map("small_town", seed)
            is_side = [s.road == RoadClass.STREET for s in town.streets]
            assert town.lengths[is_side].max() < 600.0, seed

    def test_speed_limits_belong_to_the_kind_of_road(self, town) -> None:
        limits = {(s.road, s.speed_limit_km_h) for s in town.streets}
        assert limits == {
            (RoadClass.STREET, 30.0),
            (RoadClass.ARTERIAL, 50.0),
            (RoadClass.COUNTRY_ROAD, 100.0),
        }

    def test_main_road_through_the_town_is_an_arterial(self, town) -> None:
        """Country roads end at the edge of the town."""
        middles = town.middles - (town.side_m / 2, town.side_m / 2)
        near = [math.hypot(*middle) < 500.0 for middle in middles]
        roads = {s.road for s, is_near in zip(town.streets, near) if is_near}
        assert roads == {RoadClass.STREET, RoadClass.ARTERIAL}


@pytest.mark.unit
# with seed 8, a road crosses the highway twice
@pytest.mark.parametrize("seed", [6, 8, 11, 35])
class TestHighway:
    @pytest.fixture
    def town(self, seed) -> StreetMap:
        return town_map("small_town", seed, has_highway=True)

    def test_only_ramps_lead_to_the_highway(self, town) -> None:
        """Each junction has four ramps between the highway and another road."""
        nodes = {
            is_highway: {
                node
                for s in town.streets
                if s.road != RoadClass.RAMP
                and (s.road == RoadClass.HIGHWAY) == is_highway
                for node in (s.start, s.end)
            }
            for is_highway in (True, False)
        }
        assert not nodes[True] & nodes[False]
        ramps = [s for s in town.streets if s.road == RoadClass.RAMP]
        assert len(ramps) in (4, 8)
        for s in ramps:
            assert s.one_way
            assert s.speed_limit_km_h == 50.0
            assert (s.start in nodes[True]) != (s.end in nodes[True])
            assert (s.start in nodes[False]) != (s.end in nodes[False])

    def test_nobody_turns_around_on_the_highway(self, town) -> None:
        highway = [s for s in town.streets if s.road == RoadClass.HIGHWAY]
        assert all(s.one_way and not s.demand for s in highway)
        ways = {(s.start, s.end) for s in highway}
        assert not any((end, start) in ways for start, end in ways)

    def test_ramps_cross_no_other_road(self, town) -> None:
        for i, ramp in enumerate(town.streets):
            if ramp.road != RoadClass.RAMP:
                continue
            for j, other in enumerate(town.streets):
                if {ramp.start, ramp.end} & {other.start, other.end}:
                    continue
                for a, b in itertools.pairwise(town.line(i)):
                    for c, d in itertools.pairwise(town.line(j)):
                        assert _intersection(a, b, c, d) is None

    def test_traffic_keeps_right(self, town) -> None:
        """Ramps leave the highway to the right."""
        for ramp in town.streets:
            if ramp.road != RoadClass.RAMP:
                continue
            for j, s in enumerate(town.streets):
                if s.road == RoadClass.HIGHWAY and s.end == ramp.start:
                    a, b = town.line(j)[-2:]
                    x, y = town.crossings[ramp.end]
                    turn = (b[0] - a[0]) * (y - b[1]) - (b[1] - a[1]) * (x - b[0])
                    assert turn < 0.0


@pytest.mark.unit
def test_old_town_has_a_square_instead_of_a_spiral() -> None:
    """Close to the center, there are only the square and radial main roads."""
    town = town_map("old_town")
    main = [i for i, s in enumerate(town.streets) if s.road == RoadClass.ARTERIAL]
    square = min(
        (town.middles[i] for i in main),
        key=lambda p: math.dist(p, (5_000.0, 5_000.0)),
    )
    near = [i for i in main if math.dist(town.middles[i], square) < 300.0]
    # four sides of 106 m, and at most eight radial roads
    assert 400.0 < sum(town.lengths[i] for i in near) < 4 * 110.0 + 8 * 350.0


@pytest.mark.unit
@pytest.mark.parametrize("seed", range(1, 6))
def test_nothing_but_the_square_is_inside_the_old_town_square(seed) -> None:
    """Main roads end at the edge of the square and do not run across it."""
    center = _Town(STYLES["old_town"], seed).center
    crossings = town_map("old_town", seed).crossings
    # the sides of the square are 53 m away from its middle
    assert min(math.dist(node, center) for node in crossings) > 52.0


@pytest.mark.unit
@pytest.mark.parametrize(("share", "passes_around"), [(0.0, False), (1.0, True)])
def test_main_roads_pass_through_or_around_the_center(share, passes_around) -> None:
    style = replace(STYLES["small_town"], around_share=share)
    for seed in range(5):
        center = _Town(style, seed).center
        town = style.make_map(seed)
        nearest = min(
            math.dist(town.middles[i], center)
            for i, s in enumerate(town.streets)
            if s.road == RoadClass.ARTERIAL
        )
        # roads between two of the corners, which are 400 to 600 m away
        assert nearest > 200.0 if passes_around else nearest < 60.0


@pytest.mark.unit
def test_streets_follow_rings_only_near_the_square() -> None:
    """As in real cities, see rings_main in street_measures.csv."""

    def _ring_shape(town: StreetMap, center, low: float, high: float) -> float:
        total = turned = 0.0
        for i, s in enumerate(town.streets):
            x, y = (m - c for m, c in zip(town.middles[i], center, strict=True))
            if s.road == RoadClass.ARTERIAL and low < math.hypot(x, y) < high:
                (x0, y0), (x1, y1) = (town.crossings[n] for n in (s.start, s.end))
                angle = math.atan2(y1 - y0, x1 - x0) - math.atan2(y, x)
                turned += town.lengths[i] * math.cos(4 * angle)
                total += town.lengths[i]
        return turned / total

    style = STYLES["old_town"]
    near, far = [], []
    for seed in range(1, 6):
        town, center = town_map("old_town", seed), _Town(style, seed).center
        near.append(_ring_shape(town, center, 0.0, 600.0))
        far.append(_ring_shape(town, center, 1_500.0, 4_500.0))
    assert statistics.mean(near) > 0.5
    assert abs(statistics.mean(far)) < 0.2


@pytest.mark.unit
def test_dead_ends_have_no_tiny_last_piece() -> None:
    """A dead end that is cut just after a bend ends at the bend."""
    town = _Town(STYLES["old_town"], seed=1)
    town.rng.uniform = lambda low, high: 0.6  # type: ignore[method-assign]
    nodes = [(0.0, 0.0), (59.9999, 0.0), (100.0, 0.0)]
    edges = {(0, 1): _Piece(0, 0), (1, 2): _Piece(0, 0)}
    kept: dict[tuple[int, int], _Piece] = {}
    town._add_dead_end(nodes, edges, [(0, 1), (1, 2)], 0, kept)
    assert list(kept) == [(0, 1)] and len(nodes) == 3


@pytest.mark.unit
@pytest.mark.parametrize("seed", [1, 5, 18])
def test_no_street_is_a_spiral(seed) -> None:
    """A ring road turns once around the center, and no street turns further."""
    town = _Town(STYLES["old_town"], seed)
    town.build()
    for line in town.lines:
        turned = 0.0
        for a, b, c in zip(line.points, line.points[1:], line.points[2:]):
            if a != b and b != c:
                before = math.atan2(b[1] - a[1], b[0] - a[0])
                after = math.atan2(c[1] - b[1], c[0] - b[0])
                turned += math.remainder(after - before, 2 * math.pi)
        assert abs(turned) < 2.25 * math.pi


def _collectors(town: StreetMap) -> list[set[int]]:
    """Connected groups of collectors, as streets, cut where they meet main roads."""
    at_main = {
        node
        for s in town.streets
        if s.road == RoadClass.ARTERIAL
        for node in (s.start, s.end)
    }
    groups: list[tuple[set[int], set[int]]] = []  # streets, crossings
    for i, s in enumerate(town.streets):
        if s.road == RoadClass.COLLECTOR:
            streets, nodes = {i}, {s.start, s.end}
            for group in groups[:]:
                if group[1] & {s.start, s.end} - at_main:
                    streets |= group[0]
                    nodes |= group[1]
                    groups.remove(group)
            groups.append((streets, nodes))
    assert all(nodes & at_main for _, nodes in groups)  # each reaches a main road
    return [streets for streets, _ in groups]


@pytest.mark.unit
class TestCollectors:
    @pytest.mark.parametrize("name", ["grid_city", "old_town"])
    @pytest.mark.parametrize("share", [0.0, 0.1, 0.2])
    def test_share_follows_the_style(self, name, share) -> None:
        town = town_map(name, collector_share=share)
        is_collector = [s.road == RoadClass.COLLECTOR for s in town.streets]
        found = town.lengths[is_collector].sum() / town.lengths.sum()
        assert found == pytest.approx(share, abs=0.01)

    @pytest.mark.parametrize("name", ["grid_city", "old_town"])
    def test_collectors_lead_side_streets_to_main_roads(self, name) -> None:
        town = town_map(name)
        side = Counter(
            node
            for s in town.streets
            if s.road in (RoadClass.STREET, RoadClass.LANE)
            for node in (s.start, s.end)
        )
        groups = _collectors(town)
        assert len(groups) > 50
        joining = [
            sum(side[n] for n in {n for i in g for n in _ends_of(town, i)})
            for g in groups
        ]
        assert statistics.median(joining) >= 3

    def test_collectors_do_not_change_other_streets_much(self) -> None:
        """They are existing streets, so the map keeps its shape."""
        found = [
            statistics_of(town_map("old_town", collector_share=share))
            for share in (0.0, 0.2)
        ]
        for indicator in ("streets_per_node", "dead_ends", "four_way"):
            values = [f[indicator] for f in found]
            assert values[0] == pytest.approx(values[1], abs=0.02), indicator

    def test_small_town_has_none(self) -> None:
        roads = {s.road for s in town_map("small_town").streets}
        assert RoadClass.COLLECTOR not in roads

    def test_limit_can_be_changed(self) -> None:
        style = replace(STYLES["small_town"], collector_share=0.1)
        for limit in (30.0, 40.0):
            town = replace(style, collector_limit_km_h=limit).make_map(seed=11)
            limits = {
                s.speed_limit_km_h
                for s in town.streets
                if s.road == RoadClass.COLLECTOR
            }
            assert limits == {limit}


def _ends_of(town: StreetMap, street: int) -> tuple[int, int]:
    return town.streets[street].start, town.streets[street].end


def _detour(town: StreetMap, center: tuple[float, float]) -> float:
    """Mean way by street, relative to the straight line, for trips of 200 to 800 m."""
    rng = random.Random(1)
    profile = DrivingProfile(DrivingCycle.wltc())
    near = [
        point
        for point in town.crossings
        if max(abs(point[i] - center[i]) for i in (0, 1)) < 800.0
    ]
    ratios = []
    while len(ratios) < 200:
        a, b = rng.sample(near, 2)
        if 200.0 < math.dist(a, b) < 800.0:
            ratios.append(town.route(a, b, profile).distance_m / math.dist(a, b))
    return statistics.mean(ratios)


@pytest.mark.unit
def test_quarters_make_trips_longer() -> None:
    """Without them, trips in small towns are shorter than in real ones."""
    style = STYLES["small_town"]
    with_quarters, without = (
        statistics.mean(
            _detour(
                replace(style, quarter_m=size).make_map(seed), _Town(style, seed).center
            )
            for seed in range(1, 5)
        )
        for size in (300.0, None)
    )
    assert with_quarters > without + 0.1


@pytest.mark.unit
def test_one_way_streets_follow_the_style() -> None:
    style = replace(STYLES["small_town"], one_way_share=0.5)
    town = style.make_map(seed=3)  # StreetMap checks that all places can be reached
    share = sum(s.one_way for s in town.streets) / len(town.streets)
    assert 0.15 < share < 0.6  # many are opened again, to reach all places
    assert not any(s.one_way for s in town_map("small_town", 3).streets)


@pytest.mark.unit
@pytest.mark.parametrize("share", [0.0, 0.33])
def test_one_way_main_roads_and_collectors_follow_the_style(share) -> None:
    # StreetMap checks that all places can be reached
    town = town_map("old_town", one_way_main_share=share, one_way_collector_share=share)
    for road in (RoadClass.ARTERIAL, RoadClass.COLLECTOR):
        chosen = [s.road == road for s in town.streets]
        one_way = [s.road == road and s.one_way for s in town.streets]
        found = town.lengths[one_way].sum() / town.lengths[chosen].sum()
        assert found == pytest.approx(share, abs=0.02), road


@pytest.mark.unit
def test_there_is_a_short_way_back_from_one_way_main_roads() -> None:
    town = town_map("old_town")
    profile = DrivingProfile(DrivingCycle.wltc())
    ways = [
        town.route(town.crossings[s.end], town.crossings[s.start], profile).distance_m
        for s in town.streets
        if s.one_way and s.road == RoadClass.ARTERIAL
    ]
    assert len(ways) > 100
    assert max(ways) < 10_000.0  # the map is 10 km wide
    assert statistics.median(ways) < 2_500.0


@pytest.mark.unit
def test_one_way_streets_are_everywhere_in_the_old_town() -> None:
    """Not only in the center. The limits are those of Vienna, Munich, Paris, and Rome."""
    town = town_map("old_town")
    for road in (RoadClass.LANE, RoadClass.STREET):
        chosen = [s.road == road for s in town.streets]
        one_way = [s.road == road and s.one_way for s in town.streets]
        share = town.lengths[one_way].sum() / town.lengths[chosen].sum()
        assert 0.21 < share < 0.85, road


@pytest.mark.unit
def test_same_seed_gives_the_same_map_in_another_process() -> None:
    """The order of sets of strings differs between processes."""
    code = (
        "import hashlib, json; from vrpmkr import TownStyle;"
        "town = TownStyle.small_town().make_map(seed=5);"
        "print(hashlib.sha256(json.dumps(town.to_dict()).encode()).hexdigest())"
    )
    found = {
        subprocess.run(
            [sys.executable, "-c", code],
            env=os.environ | {"PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("1", "2")
    }
    assert len(found) == 1


@pytest.mark.unit
class TestStyles:
    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"side_m": -1.0}, "side_m"),
            ({"side_m": 2_000.0}, "three times main_spacing_m"),
            ({"dead_end_share": 1.2}, "dead_end_share"),
            ({"collector_share": 0.5}, "collector_share"),
            ({"one_way_main_share": 1.5}, "one_way_main_share"),
            ({"quarter_m": 50.0}, "quarter_m"),
            ({"street_spacing_m": 20.0}, "at least 40 m apart"),
            ({"nr_villages": (3, 2)}, "increasing range"),
            ({"town_radius_m": None}, "need a town_radius_m"),
            ({"town_radius_m": 3_900.0}, "35% of side_m"),
            ({"has_square": False}, "needs has_square"),
        ],
    )
    def test_invalid_style_is_rejected(self, changes, message) -> None:
        with pytest.raises(ValueError, match=message):
            replace(STYLES["small_town"], **changes)

    def test_impossible_town_fails_with_a_reason(self) -> None:
        style = replace(STYLES["small_town"], nr_villages=(30, 30))
        with pytest.raises(TownGenerationError, match="no space for all villages"):
            style.make_map(seed=1)

    def test_map_without_connected_main_roads_is_rejected(self) -> None:
        nodes, edges = [(500.0, 500.0), (900.0, 500.0)], {(0, 1): _Piece(_MAIN, 0)}
        with pytest.raises(TownGenerationError, match="no main road crosses the map"):
            _Town(STYLES["old_town"], 1)._without_loose_main_roads(nodes, edges)

    @pytest.mark.parametrize(
        "style",
        [
            replace(STYLES["grid_city"], side_m=4_000.0, irregularity=0.4),
            replace(STYLES["old_town"], side_m=4_000.0, nr_districts=0),
            replace(STYLES["small_town"], nr_villages=(0, 0)),
            replace(STYLES["small_town"], side_m=12_000.0, nr_villages=(6, 6)),
        ],
        ids=["winding_grid", "small_old_town", "lonely_town", "many_villages"],
    )
    def test_other_styles_work(self, style) -> None:
        for seed in range(3):
            assert loose_main_roads(style.make_map(seed), style.side_m) == []


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("name", list(STYLES))
def test_held_out_maps_look_like_the_reference_cities(name) -> None:
    """The mean over 20 maps with seeds that were not used to choose the settings."""
    style = STYLES[name]
    towns = [style.make_map(seed) for seed in range(301, 321)]
    found = [statistics_of(town) for town in towns]
    for indicator, (low, high) in TARGETS[name].items():
        mean = statistics.mean(values[indicator] for values in found)
        assert low <= mean <= high, indicator
    assert all(loose_main_roads(town, style.side_m) == [] for town in towns)
    density = statistics.mean(
        crossing_density(town, style, REAL_PLACES[name][2]) for town in towns
    )
    low, high = reference_densities(name)
    assert low <= density <= high
