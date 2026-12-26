"""Unit tests for stations and depots."""

import pytest
from conftest import ORIGIN

from vrpmkr import (
    BaseStation,
    BatterySwapStation,
    ChargingStation,
    DepotNode,
    RefuelStation,
    registry,
)

pytestmark = pytest.mark.unit

HERE = {"location": (1.0, 2.0), "node_idx": 3}


class TestAllStations:
    def test_base_class_is_abstract(self) -> None:
        with pytest.raises(TypeError):
            BaseStation(**ORIGIN)

    @pytest.mark.parametrize(
        ("station_class", "kind"),
        [
            (ChargingStation, "charging"),
            (BatterySwapStation, "battery_swap"),
            (RefuelStation, "refuel"),
        ],
    )
    def test_kind_can_be_changed_but_not_the_type(self, station_class, kind) -> None:
        assert station_class(**ORIGIN).kind == kind
        special = station_class(**ORIGIN, kind="special")
        assert (special.kind, special.STATION_TYPE) == ("special", kind)
        assert station_class.make_name(3) == "station_3"

    @pytest.mark.parametrize(
        "station",
        [
            ChargingStation(**HERE, kind="CCS_150kW"),
            BatterySwapStation(**HERE, swap_duration_min=7.0),
            RefuelStation(**HERE, fill_duration_min=12.0),
        ],
        ids=lambda station: station.STATION_TYPE,
    )
    def test_dict_round_trip(self, station) -> None:
        data = station.to_dict()
        assert data["station_type"] == station.STATION_TYPE
        loaded = registry.station_from_dict(data)
        assert type(loaded) is type(station)
        assert loaded.to_dict() == data
        assert loaded.replenish_time(0.2, 0.9) == station.replenish_time(0.2, 0.9)


class TestChargingStation:
    def test_time_increases_with_the_target(self) -> None:
        station = ChargingStation(**ORIGIN)
        short, long = (station.replenish_time(0.2, target) for target in (0.5, 0.9))
        assert 0.0 <= short < long

    def test_charge_increases_with_time(self) -> None:
        station = ChargingStation(**ORIGIN)
        less, more = (station.replenish_value(0.2, minutes) for minutes in (5.0, 30.0))
        assert 0.2 < less < more <= 1.0


class TestBatterySwapStation:
    @pytest.mark.parametrize(
        ("start", "end", "minutes"),
        [(0.05, 1.0, 6.0), (0.8, 1.0, 6.0), (0.9, 0.9, 0.0)],
    )
    def test_swap_takes_a_fixed_time_if_needed(self, start, end, minutes) -> None:
        station = BatterySwapStation(**ORIGIN, swap_duration_min=6.0)
        assert station.replenish_time(start, end) == pytest.approx(minutes)

    @pytest.mark.parametrize(("minutes", "soc"), [(2.0, 0.3), (5.0, 1.0), (10.0, 1.0)])
    def test_battery_is_full_only_after_the_swap(self, minutes, soc) -> None:
        station = BatterySwapStation(**ORIGIN, swap_duration_min=5.0)
        assert station.replenish_value(0.3, minutes) == soc


class TestRefuelStation:
    @pytest.mark.parametrize(("start", "minutes"), [(0.0, 10.0), (0.5, 5.0)])
    def test_time_is_proportional_to_the_amount(self, start, minutes) -> None:
        station = RefuelStation(**ORIGIN, fill_duration_min=10.0)
        assert station.replenish_time(start, 1.0) == pytest.approx(minutes)

    def test_tank_cannot_be_more_than_full(self) -> None:
        station = RefuelStation(**ORIGIN, fill_duration_min=10.0)
        assert station.replenish_value(0.9, 100.0) == 1.0


def test_depot_dict_round_trip() -> None:
    depot = DepotNode(**HERE)
    assert DepotNode.from_dict(depot.to_dict()) == depot
