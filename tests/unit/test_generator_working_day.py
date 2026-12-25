"""
Unit tests for the calibrated request sampling: the fixed working day, time-window
widths, the share of freight stops with a window, and service times.
"""

import json
import math

import pytest

from vrpmkr import (
    FreightRequest,
    InstanceMaker,
    PassengerRequest,
    ProblemContext,
    RequestKind,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
)
from vrpmkr.network import DrivingCycle

pytestmark = pytest.mark.unit


def _requests(maker: InstanceMaker, context: ProblemContext, nr: int, arrival, timing):
    cycle = (
        DrivingCycle.cadc_urban()
        if context == ProblemContext.DARP
        else DrivingCycle.cadc_freight()
    )
    return list(maker.sample_requests(nr, arrival, timing, cycle, context).values())


@pytest.mark.parametrize("timing", list(ScenarioTiming))
@pytest.mark.parametrize("arrival", list(ScenarioArrival))
@pytest.mark.parametrize("nr", [1, 10, 160])
@pytest.mark.parametrize("context", list(ProblemContext))
def test_all_requests_fit_into_the_working_day(
    maker, context, nr, arrival, timing
) -> None:
    """The day has the same length for 10 and for 160 requests."""
    for request in _requests(maker, context, nr, arrival, timing):
        if isinstance(request, PassengerRequest):
            assert request.tw_pickup_early >= 0.0
            last, kind = request.tw_delivery_late, RequestKind.PASSENGER
        else:
            assert request.tw_early >= 0.0
            last, kind = request.tw_late, RequestKind.FREIGHT
        assert last + request.service_time < maker.WORKDAY_MIN[kind]


@pytest.mark.parametrize("timing", list(ScenarioTiming))
def test_window_widths_stay_within_their_class_ranges(maker, timing) -> None:
    arrival = ScenarioArrival.INCREASING
    for r in _requests(maker, ProblemContext.DARP, 80, arrival, timing):
        assert 10.0 <= r.tw_pickup_late - r.tw_pickup_early <= 30.0
        assert 10.0 <= r.tw_delivery_late - r.tw_delivery_early <= 30.0
    maker.freight_window_share = 1.0
    for r in _requests(maker, ProblemContext.VRPMDP, 160, arrival, timing):
        assert 30.0 <= r.tw_late - r.tw_early <= 240.0


@pytest.mark.parametrize(("share", "low", "high"), [(0.0, 0, 0), (0.75, 270, 330)])
def test_freight_window_share(maker, share, low, high) -> None:
    maker.freight_window_share = share
    requests = _requests(
        maker,
        ProblemContext.VRPL,
        400,
        ScenarioArrival.INCREASING,
        ScenarioTiming.TIGHT,
    )
    # a TIGHT or LOOSE window is at most 240 minutes wide; all others are open all day
    all_day = [r for r in requests if r.tw_late - r.tw_early > 240.0]
    assert all(r.tw_early == 0.0 for r in all_day)
    assert low <= len(requests) - len(all_day) <= high


@pytest.mark.parametrize("share", [-0.1, 1.1])
def test_freight_window_share_is_validated(maker, share) -> None:
    with pytest.raises(ValueError):
        maker.freight_window_share = share


def test_passenger_service_takes_one_minute_per_passenger(maker) -> None:
    for r in _requests(
        maker,
        ProblemContext.DARP,
        30,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
    ):
        assert r.service_time == r.load_psg


def test_delivery_window_leaves_time_for_the_direct_trip(maker) -> None:
    cycle = DrivingCycle.cadc_urban()
    for r in _requests(
        maker, ProblemContext.DARP, 80, ScenarioArrival.INCREASING, ScenarioTiming.LOOSE
    ):
        direct = cycle.time_from_dist(math.dist(r.pickup_location, r.delivery_location))
        assert r.tw_delivery_early - r.tw_pickup_late >= direct


def test_stops_without_window_are_served_in_generation_order(maker) -> None:
    """In VRPPD, no stop may deliver more than what earlier stops have picked up. That
    order must be the service order, also for the many stops that open at t = 0."""
    maker.freight_window_share = 0.0
    requests = _requests(
        maker,
        ProblemContext.VRPPD,
        40,
        ScenarioArrival.INCREASING,
        ScenarioTiming.TIGHT,
    )
    on_board = 0.0
    for request in requests:
        assert isinstance(request, FreightRequest)
        assert request.load_delivery <= on_board
        on_board += request.net_load_delta


def test_regeneration_needs_the_same_window_share(tmp_path) -> None:
    maker = InstanceMaker(seed=4)
    maker.freight_window_share = 0.5
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.TIGHT,
        context=ProblemContext.VRPB,
    )
    path = instance.to_json(tmp_path / "instance.json")
    again = maker.generate_from_json_seed(path)
    assert json.dumps(again.to_dict()) == json.dumps(instance.to_dict())
    with pytest.raises(ValueError, match="freight_window_share"):
        InstanceMaker(seed=4).generate_from_json_seed(path)


def test_regeneration_needs_the_same_initial_charge(tmp_path) -> None:
    maker = InstanceMaker(seed=4)
    maker.initial_charge = (0.3, 0.35)
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.TIGHT,
        context=ProblemContext.VRPB,
    )
    path = instance.to_json(tmp_path / "instance.json")
    again = maker.generate_from_json_seed(path)
    assert json.dumps(again.to_dict()) == json.dumps(instance.to_dict())
    with pytest.raises(ValueError, match="initial_charge"):
        InstanceMaker(seed=4).generate_from_json_seed(path)
