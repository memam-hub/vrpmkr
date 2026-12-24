"""Unit tests: routes and positions on a street map, and the generated maps."""

import itertools
import math
import random

import numpy as np
import pytest

from vrpmkr import (
    DrivingCycle,
    Network,
    NetworkNode,
    NodeType,
    RoadClass,
    Street,
    StreetMap,
    StreetPreset,
    sample_street_map,
)

pytestmark = pytest.mark.unit

STREET, ARTERIAL, HIGHWAY = RoadClass.STREET, RoadClass.ARTERIAL, RoadClass.HIGHWAY


@pytest.fixture
def block() -> StreetMap:
    """
    A square block with sides of 1 km. The street at the bottom is one-way to the right.

        3 --- 2
        |     |
        0 --> 1
    """
    return StreetMap(
        crossings=[(0.0, 0.0), (1000.0, 0.0), (1000.0, 1000.0), (0.0, 1000.0)],
        streets=[
            Street(0, 1, STREET, one_way=True),
            Street(1, 2, STREET),
            Street(2, 3, STREET),
            Street(3, 0, STREET),
        ],
    )


class TestRoutes:
    def test_one_way_street_is_only_used_in_its_direction(self, block) -> None:
        a, b = (200.0, 0.0), (700.0, 0.0)
        assert block.route(a, b).distance_m == pytest.approx(500.0)
        back = block.route(b, a)
        assert back.distance_m == pytest.approx(300 + 1000 + 1000 + 1000 + 200)
        assert back.points == [b, (1000, 0), (1000, 1000), (0, 1000), (0, 0), a]

    def test_time_and_segments_follow_the_speed_of_the_road(self, block) -> None:
        route = block.route((0.0, 500.0), (1000.0, 500.0))
        # 500 m to the bottom, 1 km along it, and 500 m up again, all at 20 km/h
        assert route.distance_m == pytest.approx(2000.0)
        assert route.time_min == pytest.approx(6.0)
        assert route.segments == [(STREET.speed_m_s, pytest.approx(6.0))]

    def test_route_is_the_fastest_and_not_the_shortest(self) -> None:
        streets = StreetMap(
            [(0.0, 0.0), (1000.0, 0.0), (500.0, 600.0)],
            [
                Street(0, 1, STREET),  # 1000 m at 20 km/h: 3 min
                Street(0, 2, HIGHWAY),  # 2 x 781 m at 60 km/h: 1.6 min
                Street(2, 1, HIGHWAY),
            ],
        )
        route = streets.route((0.0, 0.0), (1000.0, 0.0))
        assert set(route.length_m) == {HIGHWAY}
        assert route.distance_m == pytest.approx(2 * math.hypot(500, 600))

    def test_same_point(self, block) -> None:
        route = block.route((300.0, 0.0), (300.0, 0.0))
        assert (route.distance_m, route.time_min) == (0.0, 0.0)

    def test_stop_at_a_crossing_can_leave_in_any_direction(self, block) -> None:
        # the nearest street to crossing 1 is the one-way street that ends there
        assert block.route((1000.0, 0.0), (1000.0, 400.0)).distance_m == pytest.approx(
            400.0
        )
        assert block.route((0.0, 0.0), (0.0, 400.0)).distance_m == pytest.approx(400.0)

    @pytest.mark.parametrize("preset", list(StreetPreset))
    def test_times_match_an_independent_algorithm(self, preset) -> None:
        """Compare with Bellman-Ford on a map in which the stops are crossings."""
        rng = random.Random(3)
        streets = sample_street_map(preset, 5_000.0, rng)
        stops = [
            streets.snap((rng.uniform(0, 5e3), rng.uniform(0, 5e3))) for _ in "12345678"
        ]
        crossings, pieces = list(streets.crossings), []
        on_street: dict[int, list] = {}
        for p in stops:
            street, share = streets.locate(p)
            on_street.setdefault(street, []).append((share, len(crossings)))
            crossings.append(p)
        for i, s in enumerate(streets.streets):
            chain = [s.start, *(k for _, k in sorted(on_street.get(i, []))), s.end]
            pieces += [(a, b, s) for a, b in itertools.pairwise(chain)]
        tail, head, cost = [], [], []
        for a, b, s in pieces:
            minutes = math.dist(crossings[a], crossings[b]) / s.road.speed_m_s / 60.0
            for i, j in [(a, b)] if s.one_way else [(a, b), (b, a)]:
                tail.append(i)
                head.append(j)
                cost.append(minutes)
        first = len(streets.crossings)
        routes = streets.routes(stops)
        for i in range(len(stops)):
            time = np.full(len(crossings), np.inf)
            time[first + i] = 0.0
            while True:
                new = time.copy()
                np.minimum.at(new, head, time[tail] + np.array(cost))
                if np.array_equal(new, time):
                    break
                time = new
            found = [route.time_min for route in routes[i]]
            assert found == pytest.approx(list(time[first:]))

    def test_points_and_length_of_a_route_agree(self) -> None:
        streets = sample_street_map("old_town", 6_000.0, random.Random(1))
        route = streets.route((300.0, 300.0), (5_500.0, 5_000.0))
        length = sum(math.dist(p, q) for p, q in itertools.pairwise(route.points))
        assert route.distance_m == pytest.approx(length)


class TestStreetMap:
    def test_snap_moves_to_the_nearest_street(self, block) -> None:
        assert block.snap((400.0, 90.0)) == pytest.approx((400.0, 0.0))
        assert block.snap((-50.0, -80.0)) == pytest.approx((0.0, 0.0))

    def test_no_stops_on_highways(self) -> None:
        streets = StreetMap(
            [(0.0, 0.0), (1000.0, 0.0), (500.0, 600.0)],
            [Street(0, 1, HIGHWAY), Street(0, 2, STREET), Street(2, 1, STREET)],
        )
        x, y = streets.snap((500.0, 10.0))
        assert y == pytest.approx(1.2 * min(x, 1000.0 - x))
        assert y > 0.0

    def test_unreachable_crossing_is_rejected(self) -> None:
        points = [(0.0, 0.0), (1000.0, 0.0)]
        with pytest.raises(ValueError, match="cannot be reached"):
            StreetMap(points, [Street(0, 1, STREET, one_way=True)])

    def test_dict_round_trip(self, block) -> None:
        assert StreetMap.from_dict(block.to_dict()) == block


@pytest.mark.parametrize("preset", list(StreetPreset))
class TestPresets:
    def test_same_seed_same_map(self, preset) -> None:
        maps = [sample_street_map(preset, 10e3, random.Random(s)) for s in (1, 1, 2)]
        assert maps[0] == maps[1]
        assert maps[0] != maps[2]

    def test_map_fills_the_requested_area(self, preset) -> None:
        streets = sample_street_map(preset, 10e3, random.Random(4), origin=(5e3, -1e3))
        xy = np.array(streets.crossings)
        assert xy.min(0) == pytest.approx([5e3, -1e3], abs=500)
        assert xy.max(0) == pytest.approx([15e3, 9e3], abs=500)
        assert (xy.min(0) >= [5e3, -1e3]).all()
        assert (xy.max(0) <= [15e3, 9e3]).all()

    def test_streets_only_meet_at_crossings(self, preset) -> None:
        for seed in range(3):
            streets = sample_street_map(preset, 10e3, random.Random(seed))
            xy = np.array(streets.crossings)
            beg = xy[[s.start for s in streets.streets]]
            end = xy[[s.end for s in streets.streets]]

            def side(p, q, r) -> np.ndarray:
                """Side of the line p-q on which r lies, in m^2."""
                (dx, dy), (ex, ey) = (q - p).T, np.moveaxis(r - p, -1, 0)
                return dx * ey - dy * ex

            for p, q in zip(beg, end, strict=True):
                ps, qs = np.broadcast_to(p, beg.shape), np.broadcast_to(q, beg.shape)
                crosses = (side(ps, qs, beg) * side(ps, qs, end) < -1.0) & (
                    side(beg, end, ps) * side(beg, end, qs) < -1.0
                )
                assert not crosses.any()

    def test_detours_are_plausible(self, preset) -> None:
        rng = random.Random(6)
        streets = sample_street_map(preset, 10e3, rng)
        stops = [
            streets.snap((rng.uniform(0, 1e4), rng.uniform(0, 1e4))) for _ in range(30)
        ]
        detours = [
            route.distance_m / math.dist(p, q)
            for p, row in zip(stops, streets.routes(stops), strict=True)
            for q, route in zip(stops, row, strict=True)
            if math.dist(p, q) > 1_000.0
        ]
        assert min(detours) >= 1.0 - 1.0e-9
        assert 1.1 < sum(detours) / len(detours) < 1.45


def test_network_rejects_a_street_map_with_a_driving_cycle(block) -> None:
    node = NetworkNode("h_1", (0.0, 0.0), 0, NodeType.final, "depot_1")
    with pytest.raises(ValueError, match="cannot be combined"):
        Network([node], driving_cycle=DrivingCycle(), streets=block)
