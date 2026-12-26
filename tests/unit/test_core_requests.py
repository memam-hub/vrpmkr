"""Unit tests for the requests."""

import pytest

from vrpmkr import BaseRequest, FreightRequest, PassengerRequest, RequestKind

pytestmark = pytest.mark.unit


def _ride(**changes) -> PassengerRequest:
    values = {
        "pickup_location": (0.0, 0.0),
        "delivery_location": (1.0, 1.0),
        "pickup_node_idx": 1,
        "delivery_node_idx": 2,
        "load_psg": 2,
        "tw_pickup_early": 0.0,
        "tw_pickup_late": 10.0,
        "tw_delivery_early": 10.0,
        "tw_delivery_late": 20.0,
    }
    return PassengerRequest(**(values | changes))


def _stop(**changes) -> FreightRequest:
    values = {
        "location": (0.0, 0.0),
        "node_idx": 1,
        "load_pickup": 50.0,
        "service_time_pickup": 3.0,
        "tw_early": 0.0,
        "tw_late": 50.0,
    }
    return FreightRequest(**(values | changes))


def test_values_of_a_ride() -> None:
    ride = _ride()
    assert (ride.load_psg, ride.service_time, ride.peak_load) == (2, 1.0, 2.0)
    assert PassengerRequest.make_name(3) == "request_3"


@pytest.mark.parametrize(
    ("pickup", "delivery", "kind", "net_load", "peak_load", "service_time"),
    [
        (50.0, 0.0, "is_pickup_only", 50.0, 50.0, 3.0),
        (0.0, 40.0, "is_delivery_only", -40.0, 40.0, 2.0),
        # an agent has to carry 30 kg here, although the load only changes by 10 kg
        (30.0, 20.0, "is_mixed", 10.0, 30.0, 5.0),
    ],
)
def test_values_of_a_freight_stop(
    pickup, delivery, kind, net_load, peak_load, service_time
) -> None:
    stop = _stop(
        load_pickup=pickup,
        load_delivery=delivery,
        service_time_pickup=3.0 if pickup else 0.0,
        service_time_delivery=2.0 if delivery else 0.0,
    )
    kinds = ("is_pickup_only", "is_delivery_only", "is_mixed")
    assert [name for name in kinds if getattr(stop, name)] == [kind]
    assert stop.net_load_delta == net_load
    assert stop.peak_load == peak_load
    assert stop.service_time == service_time


@pytest.mark.parametrize(
    ("make", "changes"),
    [
        (_ride, {"load_psg": -1}),
        (_ride, {"pickup_node_idx": -1}),
        (_ride, {"service_time": -1.0}),
        (
            _ride,
            {"tw_pickup_early": 25.0, "tw_pickup_late": 30.0},
        ),  # after the delivery
        (_ride, {"tw_delivery_early": 25.0}),
        (_stop, {"load_pickup": 0.0}),  # neither a pickup nor a delivery
        (_stop, {"load_pickup": -10.0}),
        (_stop, {"tw_early": 100.0}),
    ],
)
def test_invalid_values_raise(make, changes) -> None:
    with pytest.raises(ValueError):
        make(**changes)


@pytest.mark.parametrize(
    ("request_", "kind"),
    [
        (_ride(), RequestKind.PASSENGER),
        (_stop(load_delivery=20.0), RequestKind.FREIGHT),
    ],
    ids=["ride", "stop"],
)
def test_dict_round_trip(request_, kind) -> None:
    data = request_.to_dict()
    assert data["kind"] == kind
    for request_class in (type(request_), BaseRequest):
        assert request_class.from_dict(data) == request_
