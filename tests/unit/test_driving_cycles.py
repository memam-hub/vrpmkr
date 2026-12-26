"""Unit tests: driving cycles, and how agents drive with them."""

import itertools

import numpy as np
import pytest

from vrpmkr import DrivingCycle, DrivingProfile, RoadClass, TrafficLevel

pytestmark = pytest.mark.unit

WLTC = DrivingCycle.wltc()
LOW, MEDIUM, HIGH, EXTRA_HIGH = range(4)


def _km_h(pace) -> float:
    """Average speed, including the time at a standstill."""
    return 0.06 / sum(t for _, t in pace)


def _distance(pace) -> float:
    """Distance covered per meter of road, which has to be 1."""
    return sum(speed * minutes * 60.0 for speed, minutes in pace)


class TestWltc:
    @pytest.mark.parametrize(
        ("phase", "seconds", "meters", "stopped", "km_h"),
        [
            (LOW, 589, 3095, 156, 18.9),
            (MEDIUM, 433, 4756, 48, 39.5),
            (HIGH, 455, 7162, 31, 56.7),
            (EXTRA_HIGH, 323, 8254, 7, 92.0),
        ],
    )
    def test_phases_match_the_published_values(
        self, phase, seconds, meters, stopped, km_h
    ) -> None:
        """Published for class 3b, e.g., at dieselnet.com/standards/cycles/wltp.php."""
        speeds = WLTC.phases[phase]
        mean = sum(v * share for v, share in speeds)
        assert mean * 3.6 == pytest.approx(km_h, abs=0.05)
        assert mean * seconds == pytest.approx(meters, abs=1.0)
        # includes a part of the time below 10 km/h
        standing = speeds[0][1] * seconds
        assert speeds[0][0] == 0.0
        assert stopped <= standing <= stopped + 20.0

    @pytest.mark.parametrize(
        ("road", "limit", "dense", "light"),
        [
            (RoadClass.LANE, 30.0, 17.4, 26.3),
            (RoadClass.COLLECTOR, 30.0, 17.4, 26.3),
            (RoadClass.STREET, 50.0, 18.9, 36.7),
            (RoadClass.ARTERIAL, 50.0, 36.7, 42.6),
            (RoadClass.COUNTRY_ROAD, 100.0, 56.7, 83.5),
            (RoadClass.HIGHWAY, 130.0, 92.0, 92.0),
            (RoadClass.RAMP, 50.0, 36.7, 42.6),
        ],
    )
    def test_road_limit_and_traffic_decide_the_speed(
        self, road, limit, dense, light
    ) -> None:
        for traffic, km_h in (
            (TrafficLevel.DENSE, dense),
            (TrafficLevel.LIGHT, light),
        ):
            pace = DrivingProfile(WLTC, traffic=traffic).pace(road.cycle_phase, limit)
            assert _km_h(pace) == pytest.approx(km_h, abs=0.05)

    def test_long_city_trips_are_faster(self) -> None:
        km_h = [0.06 * d / WLTC.time_from_dist(d) for d in (300.0, 1e3, 3e3, 1e4)]
        assert km_h == sorted(km_h)
        assert 20.0 < km_h[0] < km_h[-1] < 36.7  # between side streets and main roads


class TestCaps:
    @pytest.mark.parametrize("phase", range(4))
    @pytest.mark.parametrize("cap", [25.0, 50.0, 80.0, None])
    def test_cap_keeps_the_distance_and_the_time_standing(self, phase, cap) -> None:
        free = DrivingProfile(WLTC).pace(phase, None)
        capped = DrivingProfile(WLTC, cap).pace(phase, None)
        assert _distance(capped) == pytest.approx(1.0)
        assert capped[0] == free[0]
        assert capped[0][0] == 0.0
        if cap is not None:
            assert max(v for v, _ in capped) <= cap / 3.6

    def test_the_lower_cap_applies(self) -> None:
        slow = DrivingProfile(WLTC, 60.0)
        assert slow.pace(HIGH, 100.0) == DrivingProfile(WLTC).pace(HIGH, 60.0)
        assert slow.pace(HIGH, 50.0) == DrivingProfile(WLTC).pace(HIGH, 50.0)

    def test_time_matches_a_calculation_by_hand(self) -> None:
        # half of the time at 20 m/s and a quarter at 10 m/s: 12.5 m/s on average
        cycle = DrivingCycle(phases=(((0.0, 0.25), (10.0, 0.25), (20.0, 0.5)),))
        # 1 km: 80 s, of which 20 s standing, 20 s at 10 m/s (200 m), 40 s at 20 m/s
        assert dict(cycle.segments_from_dist(1000.0)) == pytest.approx(
            {0.0: 20 / 60, 10.0: 20 / 60, 20.0: 40 / 60}
        )
        # with 16 m/s, the 800 m take 50 s
        capped = DrivingProfile(cycle, 16.0 * 3.6).segments(1000.0)
        assert dict(capped) == pytest.approx({0.0: 20 / 60, 10.0: 20 / 60, 16.0: 5 / 6})

    def test_top_speed_without_effect_is_left_out(self) -> None:
        city = DrivingProfile(WLTC, 80.0)
        assert city.simplified() == DrivingProfile(WLTC)
        highway = [(EXTRA_HIGH, 130.0)]
        assert city.simplified(highway) == city
        assert DrivingProfile(WLTC, 150.0).simplified(highway) == DrivingProfile(WLTC)


class TestStraightLineTrips:
    def test_no_distance_takes_no_time(self) -> None:
        assert WLTC.segments_from_dist(0.0) == [(0.0, 0.0)]
        assert WLTC.time_from_dist(0.0) == 0.0

    def test_longer_trips_take_longer(self) -> None:
        times = [WLTC.time_from_dist(float(d)) for d in range(0, 12_000, 25)]
        assert all(t2 > t1 for t1, t2 in itertools.pairwise(times))

    @pytest.mark.parametrize("traffic", list(TrafficLevel))
    def test_segments_cover_the_distance_and_the_time(self, traffic) -> None:
        profile = DrivingProfile(WLTC, 45.0, traffic)
        distances = np.array([[0.0, 150.0], [2_700.0, 14_000.0]])
        for distance, time in zip(
            distances.flat, profile.times_min(distances).flat, strict=True
        ):
            segments = profile.segments(float(distance))
            assert sum(t for _, t in segments) == pytest.approx(time)
            assert _distance(segments) == pytest.approx(distance)

    def test_constant_speed(self) -> None:
        cycle = DrivingCycle.constant(12.5)
        assert cycle.segments_from_dist(1500.0) == [(12.5, pytest.approx(2.0))]
        assert cycle.time_from_dist(12_345.0) == pytest.approx(12_345.0 / 12.5 / 60)


@pytest.mark.parametrize("cycle", [WLTC, DrivingCycle.constant(8.0)])
def test_dict_round_trip(cycle) -> None:
    loaded = DrivingCycle.from_dict(cycle.to_dict())
    assert loaded == cycle
    assert hash(loaded) == hash(cycle)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"phases": ()}, "phases"),
        ({"phases": (((0.0, 1.0),),)}, "never moves"),
        ({"phases": (((-1.0, 1.0),),)}, "speeds of phase 0"),
        ({"phases": (((9.0, 0.5),),)}, "time shares of phase 0"),
        ({"phases": (((9.0, 1.0),),), "anchors": ((0.0, (0.5, 0.5)),)}, "per phase"),
        ({"phases": (((9.0, 1.0),),), "speed_limit_km_h": 0.0}, "speed_limit"),
    ],
)
def test_invalid_cycle_is_rejected(kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        DrivingCycle(**kwargs)


def test_speed_of_zero_is_rejected() -> None:
    with pytest.raises(ValueError, match="speed_m_s"):
        DrivingCycle.constant(0.0)
