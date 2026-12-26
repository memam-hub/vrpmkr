"""Unit tests: street maps and the fastest routes on them."""

import math
import random

import numpy as np
import pytest
from conftest import STYLES, town_map

from vrpmkr import (
    DrivingCycle,
    DrivingProfile,
    RoadClass,
    Street,
    StreetMap,
    StreetPosition,
)

pytestmark = pytest.mark.unit

A, B, C, D = (0.0, 0.0), (6000.0, 0.0), (6000.0, 6000.0), (0.0, 6000.0)
HIGHWAY = RoadClass.HIGHWAY


def _at_limit(max_speed_km_h: float | None = None) -> DrivingProfile:
    """A vehicle that always drives as fast as it can and may."""
    return DrivingProfile(DrivingCycle.constant(100.0), max_speed_km_h)


def _minutes(route) -> float:
    return sum(t for _, t in route.segments)


class TestRoutes:
    def test_fast_vehicle_takes_the_highway(self, town) -> None:
        route = town.route(A, B, _at_limit())
        assert route.points == [A, (3000.0, 4000.0), B]
        assert route.distance_m == pytest.approx(10_000.0)
        assert route.segments == [(pytest.approx(120 / 3.6), pytest.approx(5.0))]

    def test_slow_vehicle_takes_the_direct_street(self, town) -> None:
        # the highway would take 10 min at 60 km/h
        route = town.route(A, B, _at_limit(60.0))
        assert route.points == [A, B]
        assert route.distance_m == pytest.approx(6_000.0)
        assert route.segments == [(pytest.approx(50 / 3.6), pytest.approx(7.2))]

    def test_top_speed_also_applies_below_the_limit(self, town) -> None:
        route = town.route(A, B, _at_limit(40.0))
        assert route.segments == [(pytest.approx(40 / 3.6), pytest.approx(9.0))]

    def test_one_way_street_makes_the_way_back_longer(self, town) -> None:
        there, back = town.route(C, D, _at_limit()), town.route(D, C, _at_limit())
        assert there.distance_m == pytest.approx(6_000.0)
        assert back.points == [D, A, (3000.0, 4000.0), B, C]
        assert back.distance_m == pytest.approx(22_000.0)
        assert _minutes(back) == pytest.approx(12.0 + 5.0 + 12.0)

    def test_stops_on_the_same_one_way_street(self, town) -> None:
        first, second = (5000.0, 6000.0), (2000.0, 6000.0)
        assert town.route(first, second, _at_limit()).points == [first, second]
        around = town.route(second, first, _at_limit())
        assert around.points == [second, D, A, (3000.0, 4000.0), B, C, first]
        assert around.distance_m == pytest.approx(2e3 + 6e3 + 10e3 + 6e3 + 1e3)

    def test_segments_combine_the_speeds_of_all_streets(self, town) -> None:
        route = town.route((1000.0, 0.0), (0.0, 3000.0), _at_limit())
        assert route.points == [(1000.0, 0.0), A, (0.0, 3000.0)]
        assert route.segments == [
            (pytest.approx(30 / 3.6), pytest.approx(6.0)),
            (pytest.approx(50 / 3.6), pytest.approx(1.2)),
        ]

    def test_same_place(self, town) -> None:
        route = town.route((300.0, 0.0), (300.0, 0.0), _at_limit())
        assert (route.distance_m, route.segments) == (0.0, [(0.0, 0.0)])

    def test_stop_at_the_end_of_a_one_way_street_can_leave(self) -> None:
        # the first street with crossing 1 is the one-way street that ends there
        streets = StreetMap(
            [A, B, C],
            [
                Street(0, 1, 50.0, one_way=True),
                Street(1, 2, 50.0),
                Street(2, 0, 50.0, one_way=True),
            ],
        )
        assert streets.route(B, C, _at_limit()).points == [B, C]
        assert streets.route(C, B, _at_limit()).points == [C, B]
        # also if rounding moved it away from the crossing a little
        assert streets.route(
            (5999.999, 0.0), C, _at_limit()
        ).distance_m == pytest.approx(6e3)

    def test_equally_fast_routes_do_not_depend_on_rounding(self) -> None:
        """Both ways around the block add up the same times in another order."""
        steps = [0.0, 100.1, 300.3, 700.7]
        top = [(x, 100.0) for x in steps]
        low = [(x, 0.0) for x in steps]
        n = len(steps)
        rungs = [Street(i, n + i, 50.0) for i in (0, n - 1)]
        rows = [Street(k + i, k + i + 1, 50.0) for k in (0, n) for i in range(n - 1)]
        for streets in (rungs + rows, rungs + rows[::-1]):
            town = StreetMap(top + low, streets)
            back = town.route(low[-1], top[0], _at_limit()).points
            assert town.route(low[-1], top[0], _at_limit()).points == back
            assert len(back) == n + 1

    def test_times_match_an_independent_algorithm(self) -> None:
        """Compare with Floyd-Warshall on a random map with stops at the crossings."""
        rng = random.Random(3)
        side = 6
        crossings = [
            (1000.0 * i + rng.uniform(-300, 300), 1000.0 * j + rng.uniform(-300, 300))
            for i in range(side)
            for j in range(side)
        ]
        streets = []
        for i in range(side * side):
            for j in ([i + side] if i + side < side * side else []) + (
                [i + 1] if (i + 1) % side else []
            ):
                inner = 0 < i // side < side - 1 and 0 < i % side < side - 1
                streets.append(
                    Street(i, j, rng.choice([30, 50, 100]), one_way=inner and i % 2 > 0)
                )
        town = StreetMap(crossings, streets)
        for top_speed in (None, 60.0):
            time = np.full((side**2, side**2), np.inf)
            np.fill_diagonal(time, 0.0)
            for s in streets:
                speed = min(s.speed_limit_km_h, top_speed or math.inf) / 3.6
                t = math.dist(crossings[s.start], crossings[s.end]) / speed / 60.0
                time[s.start, s.end] = t
                if not s.one_way:
                    time[s.end, s.start] = t
            for k in range(side**2):
                time = np.minimum(time, time[:, [k]] + time[[k], :])
            routes = town.routes(crossings, _at_limit(top_speed))
            assert np.allclose(routes.times_min, time, atol=1.0e-6)
            for i, j in np.ndindex(time.shape):
                route = routes.route(i, j)
                assert _minutes(route) == pytest.approx(routes.times_min[i, j])
                assert route.distance_m == pytest.approx(routes.distances_m[i, j])
                length = sum(map(math.dist, route.points, route.points[1:]))
                assert route.distance_m == pytest.approx(length)

    def test_kept_routes_belong_to_the_vehicle_and_the_points(self, town) -> None:
        def _meters(first, second, top_speed=None):
            points = [first, second]
            return town.routes(points, _at_limit(top_speed)).distances_m[0, 1]

        assert _meters(A, B) == pytest.approx(10_000.0)
        assert _meters(A, B, 60.0) == pytest.approx(6_000.0)
        assert _meters(A, C, 60.0) == pytest.approx(12_000.0)
        assert town.routes([A, B], _at_limit(120.0)) is town.routes([A, B], _at_limit())

    @pytest.mark.parametrize("name", list(STYLES))
    def test_table_of_routes_agrees_with_single_routes(self, name) -> None:
        town, profile = town_map(name), DrivingProfile(DrivingCycle.wltc())
        places = town.sampler(town.demand)
        points = [places(i / 24) for i in range(25)]
        # two stops on one street, in both directions, and one at a crossing
        street = next(i for i, s in enumerate(town.streets) if s.one_way or i > 500)
        points += [
            town.coordinates(StreetPosition(street, share)) for share in (0.0, 0.3, 0.7)
        ]
        table = town.routes(points, profile)
        for i, j in np.ndindex(table.times_min.shape):
            route = town.route(points[i], points[j], profile)
            assert table.route(i, j).points == route.points
            assert table.times_min[i, j] == pytest.approx(route.time_min)
            assert table.distances_m[i, j] == pytest.approx(route.distance_m)

    @pytest.mark.parametrize("top_speed", [None, 60.0])
    def test_no_trip_is_longer_than_the_upper_limit(self, town, top_speed) -> None:
        depot, profile = (4000.0, 0.0), _at_limit(top_speed)
        there, back = town.longest_trips_min([depot], profile)
        stops = [town.sampler(town.demand)(i / 50) for i in range(51)]
        longest_there = max(_minutes(town.route(depot, p, profile)) for p in stops)
        longest_back = max(_minutes(town.route(p, depot, profile)) for p in stops)
        # at most one street longer (12 min)
        assert longest_there <= there <= longest_there + 12.0
        assert longest_back <= back <= longest_back + 12.0


class TestPlaces:
    def test_snap_moves_to_the_nearest_street(self, town) -> None:
        assert town.snap((400.0, -90.0)) == pytest.approx((400.0, 0.0))
        assert town.snap((-50.0, -80.0)) == pytest.approx(A)

    def test_no_stops_on_highways(self, town) -> None:
        x, y = town.snap((3000.0, 3900.0))
        assert (x, y) == pytest.approx((3000.0, 6000.0))

    def test_sampler_covers_all_streets_that_allow_stops(self, town) -> None:
        place = town.sampler(town.demand)
        points = [place(share) for share in (0.0, 0.125, 0.5, 0.875, 1.0)]
        assert points == [A, (3000.0, 0.0), C, (0.0, 3000.0), A]

    def test_sampler_follows_the_weights(self, town) -> None:
        place = town.sampler(np.array([0.0, 1.0, 0.0, 3.0, 0.0, 0.0]))
        assert place(0.125) == pytest.approx((6000.0, 3000.0))
        assert place(0.625) == pytest.approx((0.0, 3000.0))
        assert place(1.0) == pytest.approx(A)


class TestInvalidMaps:
    @pytest.mark.parametrize(
        ("streets", "message"),
        [
            ([Street(0, 1, 50.0, one_way=True)], "cannot be reached"),
            ([Street(0, 5, 50.0)], "unknown crossing"),
            ([Street(0, 1, 50.0, HIGHWAY)], "no street allows stops"),
        ],
    )
    def test_invalid_streets_are_rejected(self, streets, message) -> None:
        with pytest.raises(ValueError, match=message):
            StreetMap([A, B], streets)

    def test_street_without_length_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="positive length"):
            StreetMap([A, A], [Street(0, 1, 50.0)])

    def test_street_to_itself_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="two different crossings"):
            Street(1, 1, 50.0)


def test_dict_round_trip(town) -> None:
    assert StreetMap.from_dict(town.to_dict()) == town


class TestBends:
    """A winding street from (0, 0) over (300, 400) and (300, 1000) to (1000, 1000)."""

    @pytest.fixture
    def winding(self) -> StreetMap:
        bends = ((300.0, 400.0), (300.0, 1000.0))
        return StreetMap(
            [(0.0, 0.0), (1000.0, 1000.0), (2000.0, 1000.0)],
            [
                Street(0, 1, 36.0, demand=2.0, bends=bends),
                Street(1, 2, 36.0, demand=0.5),
            ],
        )

    def test_routes_follow_the_bends(self, winding) -> None:
        route = winding.route((150.0, 200.0), (1500.0, 1000.0), _at_limit())
        assert route.distance_m == pytest.approx(250 + 600 + 700 + 500)
        assert route.points == [
            pytest.approx((150.0, 200.0)),
            (300.0, 400.0),
            (300.0, 1000.0),
            (1000.0, 1000.0),
            pytest.approx((1500.0, 1000.0)),
        ]
        back = winding.route((1500.0, 1000.0), (150.0, 200.0), _at_limit())
        assert back.points == route.points[::-1]

    def test_part_of_a_street(self, winding) -> None:
        route = winding.route((300.0, 900.0), (240.0, 320.0), _at_limit())
        assert route.distance_m == pytest.approx(500 + 100)
        assert route.points == [
            pytest.approx((300.0, 900.0)),
            (300.0, 400.0),
            pytest.approx((240.0, 320.0)),
        ]

    def test_positions_survive_a_round_trip(self, winding) -> None:
        for share in (0.0, 0.2, 500 / 1800, 0.7, 1.0):
            point = winding.coordinates(StreetPosition(0, share))
            assert winding.locate(point) == (0, pytest.approx(share))

    def test_demand_counts_the_length(self, winding) -> None:
        assert list(winding.demand) == pytest.approx([2.0 * 1800, 0.5 * 1000])

    def test_dict_round_trip(self, winding) -> None:
        assert StreetMap.from_dict(winding.to_dict()) == winding
