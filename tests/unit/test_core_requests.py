"""Unit tests for evrpgen.core request classes."""

import pytest

from evrpgen import BaseRequest, FreightRequest, PassengerRequest, RequestKind

pytestmark = pytest.mark.unit


class TestPassengerRequest:
    def _make(self, **overrides) -> PassengerRequest:
        defaults = dict(  # noqa: C408
            pickup_location=(0.0, 0.0),
            delivery_location=(1.0, 1.0),
            pickup_node_idx=1,
            delivery_node_idx=2,
            load_psg=2,
            tw_pickup_early=0.0,
            tw_pickup_late=10.0,
            tw_delivery_early=10.0,
            tw_delivery_late=20.0,
        )
        defaults.update(overrides)
        return PassengerRequest(**defaults)

    def test_valid_construction(self) -> None:
        r = self._make()
        assert r.load_psg == 2
        assert r.service_time == 1.0
        assert r.peak_load == 2.0

    @pytest.mark.parametrize(
        "field,value",
        [
            ("load_psg", -1),
            ("pickup_node_idx", -1),
            ("service_time", -1.0),
        ],
    )
    def test_negative_fields_raise(self, field, value) -> None:
        with pytest.raises(ValueError):
            self._make(**{field: value})

    def test_tw_pickup_late_after_delivery_early_raises(self) -> None:
        with pytest.raises(ValueError):
            self._make(tw_pickup_late=15.0, tw_delivery_early=10.0)

    def test_tw_delivery_early_after_late_raises(self) -> None:
        with pytest.raises(ValueError):
            self._make(tw_delivery_early=25.0, tw_delivery_late=20.0)

    def test_to_dict_from_dict_round_trip(self) -> None:
        r = self._make()
        data = r.to_dict()
        assert data["kind"] == RequestKind.PASSENGER
        r2 = PassengerRequest.from_dict(data)
        assert r2 == r

    def test_base_request_dispatch(self) -> None:
        r = self._make()
        data = r.to_dict()
        r2 = BaseRequest.from_dict(data)
        assert isinstance(r2, PassengerRequest)
        assert r2 == r

    def test_make_name(self) -> None:
        assert PassengerRequest.make_name(3) == "request_3"


class TestFreightRequest:
    def _make(self, **overrides) -> FreightRequest:
        defaults = dict(  # noqa: C408
            location=(0.0, 0.0),
            node_idx=1,
            load_pickup=50.0,
            service_time_pickup=3.0,
            tw_early=0.0,
            tw_late=50.0,
        )
        defaults.update(overrides)
        return FreightRequest(**defaults)

    def test_valid_pickup_only_construction(self) -> None:
        r = self._make()
        assert r.is_pickup_only
        assert not r.is_delivery_only
        assert not r.is_mixed
        assert r.net_load_delta == 50.0
        assert r.service_time == 3.0
        assert r.peak_load == 50.0

    def test_valid_delivery_only_construction(self) -> None:
        r = self._make(
            load_pickup=0.0,
            load_delivery=40.0,
            service_time_pickup=0.0,
            service_time_delivery=4.0,
        )
        assert r.is_delivery_only
        assert not r.is_pickup_only
        assert r.net_load_delta == -40.0
        assert r.peak_load == 40.0

    def test_mixed_construction(self) -> None:
        r = self._make(
            load_pickup=30.0,
            load_delivery=20.0,
            service_time_delivery=2.0,
            service_time_pickup=3.0,
        )
        assert r.is_mixed
        assert not r.is_pickup_only
        assert not r.is_delivery_only
        assert r.net_load_delta == 10.0
        assert r.service_time == 5.0
        # peak_load is the larger of the two, not the net: an agent must be
        # carrying at least 30kg to deliver it, even though the net effect
        # of this stop is only +10kg
        assert r.peak_load == 30.0

    def test_zero_pickup_and_delivery_raises(self) -> None:
        with pytest.raises(ValueError):
            self._make(load_pickup=0.0)

    def test_negative_load_raises(self) -> None:
        with pytest.raises(ValueError):
            self._make(load_pickup=-10.0)

    def test_tw_early_after_late_raises(self) -> None:
        with pytest.raises(ValueError):
            self._make(tw_early=100.0, tw_late=50.0)

    def test_to_dict_from_dict_round_trip(self) -> None:
        r = self._make(load_pickup=30.0, load_delivery=20.0)
        data = r.to_dict()
        assert data["kind"] == RequestKind.FREIGHT
        r2 = FreightRequest.from_dict(data)
        assert r2 == r

    def test_base_request_dispatch(self) -> None:
        r = self._make()
        r2 = BaseRequest.from_dict(r.to_dict())
        assert isinstance(r2, FreightRequest)
        assert r2 == r
