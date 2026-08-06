"""Unit tests for evrpgen.network.DrivingCycle."""

import itertools

import pytest

from evrpgen.network import DrivingCycle

pytestmark = pytest.mark.unit

DISTANCES_M = [0.0, 100.0, 1_000.0, 5_000.0, 20_000.0, 100_000.0]


@pytest.fixture(params=["cadc_urban", "cadc_freight", "constant"])
def drive_cycle(request) -> DrivingCycle:
    if request.param == "cadc_urban":
        return DrivingCycle.cadc_urban()
    if request.param == "cadc_freight":
        return DrivingCycle.cadc_freight()
    return DrivingCycle.constant(10.0)


class TestDrivingCyclePresets:
    def test_constructs_without_raising(self, drive_cycle) -> None:
        assert drive_cycle.anchors

    def test_time_from_dist_is_non_decreasing(self, drive_cycle) -> None:
        times = [drive_cycle.time_from_dist(d) for d in DISTANCES_M]
        assert all(t2 >= t1 for t1, t2 in itertools.pairwise(times))

    def test_time_from_dist_is_non_negative(self, drive_cycle) -> None:
        for d in DISTANCES_M:
            assert drive_cycle.time_from_dist(d) >= 0.0

    def test_to_dict_from_dict_round_trip(self, drive_cycle) -> None:
        drive_cycle_2 = DrivingCycle.from_dict(drive_cycle.to_dict())
        for d in DISTANCES_M:
            assert drive_cycle_2.time_from_dist(d) == pytest.approx(
                drive_cycle.time_from_dist(d)
            )


class TestConstantProfile:
    def test_matches_distance_over_speed_exactly(self) -> None:
        speed = 12.5
        drive_cycle_2 = DrivingCycle.constant(speed)
        for d in [0.0, 100.0, 12_345.0]:
            expected_min = (d / speed) / 60.0
            assert drive_cycle_2.time_from_dist(d) == pytest.approx(expected_min)

    def test_non_positive_speed_raises(self) -> None:
        with pytest.raises(ValueError):
            DrivingCycle.constant(0.0)
        with pytest.raises(ValueError):
            DrivingCycle.constant(-5.0)


class TestUrbanVsTruckProfile:
    def test_freight_is_slower_than_urban_at_the_same_distance(self) -> None:
        # cadc_freight() models a light-duty urban delivery van, sharing
        # cadc_urban()'s speed bands and anchor distances, but inclines
        # every anchor toward the lower speed bands relative to urban --
        # reflecting more frequent curb-to-curb stops and load-discouraged
        # acceleration. So, on the same trip, freight should take *at least*
        # as long as urban, not less.
        urban = DrivingCycle.cadc_urban()
        freight = DrivingCycle.cadc_freight()
        d = 50_000.0
        assert freight.time_from_dist(d) >= urban.time_from_dist(d)
