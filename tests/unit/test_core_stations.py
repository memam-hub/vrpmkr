"""Unit tests for evrpgen.core station classes (BaseStation hierarchy)."""

import pytest

from evrpgen import BaseStation, BatterySwapStation, ChargingStation, RefuelStation

pytestmark = pytest.mark.unit


class TestBaseStationIsAbstract:
    def test_cannot_instantiate_base_station(self) -> None:
        with pytest.raises(TypeError):
            BaseStation(location=(0.0, 0.0), node_idx=0)


class TestChargingStation:
    def test_default_kind_and_type(self) -> None:
        cs = ChargingStation(location=(0.0, 0.0), node_idx=0)
        assert cs.kind == "charging"
        assert cs.STATION_TYPE == "charging"

    def test_kind_overridable_per_instance(self) -> None:
        cs = ChargingStation(location=(0.0, 0.0), node_idx=0, kind="CCS_150kW")
        assert cs.kind == "CCS_150kW"
        assert cs.STATION_TYPE == "charging"  # class identity unaffected

    def test_replenish_time_increases_with_target(self) -> None:
        cs = ChargingStation(location=(0.0, 0.0), node_idx=0)
        t1 = cs.replenish_time(0.2, 0.5)
        t2 = cs.replenish_time(0.2, 0.9)
        assert 0.0 <= t1 < t2

    def test_replenish_value_increases_with_dwell(self) -> None:
        cs = ChargingStation(location=(0.0, 0.0), node_idx=0)
        v1 = cs.replenish_value(0.2, 5.0)
        v2 = cs.replenish_value(0.2, 30.0)
        assert 0.2 <= v1 <= v2 <= 1.0

    def test_to_dict_from_dict_round_trip(self) -> None:
        cs = ChargingStation(location=(1.0, 2.0), node_idx=3, kind="CCS_150kW")
        data = cs.to_dict()
        assert data["station_type"] == "charging"
        cs2 = ChargingStation.from_dict(data)
        assert cs2.kind == "CCS_150kW"
        assert cs2.replenish_time(0.2, 0.9) == pytest.approx(
            cs.replenish_time(0.2, 0.9)
        )


class TestBatterySwapStation:
    def test_default_kind(self) -> None:
        bs = BatterySwapStation(location=(0.0, 0.0), node_idx=0)
        assert bs.kind == "battery_swap"
        assert bs.STATION_TYPE == "battery_swap"

    def test_swap_time_is_fixed_regardless_of_starting_level(self) -> None:
        bs = BatterySwapStation(location=(0.0, 0.0), node_idx=0, swap_duration_min=6.0)
        assert bs.replenish_time(0.05, 1.0) == pytest.approx(6.0)
        assert bs.replenish_time(0.8, 1.0) == pytest.approx(6.0)

    def test_no_swap_needed_if_already_at_target(self) -> None:
        bs = BatterySwapStation(location=(0.0, 0.0), node_idx=0)
        assert bs.replenish_time(0.9, 0.9) == 0.0

    def test_replenish_value_full_after_swap_duration(self) -> None:
        bs = BatterySwapStation(location=(0.0, 0.0), node_idx=0, swap_duration_min=5.0)
        assert bs.replenish_value(0.1, 5.0) == 1.0
        assert bs.replenish_value(0.1, 10.0) == 1.0

    def test_replenish_value_unchanged_before_swap_completes(self) -> None:
        bs = BatterySwapStation(location=(0.0, 0.0), node_idx=0, swap_duration_min=5.0)
        assert bs.replenish_value(0.3, 2.0) == 0.3

    def test_to_dict_from_dict_round_trip(self) -> None:
        bs = BatterySwapStation(location=(0.0, 0.0), node_idx=0, swap_duration_min=7.0)
        bs2 = BatterySwapStation.from_dict(bs.to_dict())
        assert bs2.swap_duration_min == 7.0


class TestRefuelStation:
    def test_default_kind(self) -> None:
        rs = RefuelStation(location=(0.0, 0.0), node_idx=0)
        assert rs.kind == "refuel"
        assert rs.STATION_TYPE == "refuel"

    def test_full_refuel_time_matches_fill_duration(self) -> None:
        rs = RefuelStation(location=(0.0, 0.0), node_idx=0, fill_duration_min=10.0)
        assert rs.replenish_time(0.0, 1.0) == pytest.approx(10.0)

    def test_partial_refuel_time_proportional(self) -> None:
        rs = RefuelStation(location=(0.0, 0.0), node_idx=0, fill_duration_min=10.0)
        assert rs.replenish_time(0.5, 1.0) == pytest.approx(5.0)

    def test_replenish_value_caps_at_one(self) -> None:
        rs = RefuelStation(location=(0.0, 0.0), node_idx=0, fill_duration_min=10.0)
        assert rs.replenish_value(0.9, 100.0) == 1.0

    def test_to_dict_from_dict_round_trip(self) -> None:
        rs = RefuelStation(location=(0.0, 0.0), node_idx=0, fill_duration_min=12.0)
        rs2 = RefuelStation.from_dict(rs.to_dict())
        assert rs2.fill_duration_min == 12.0


class TestStationMakeName:
    def test_make_name_shared_across_subclasses(self) -> None:
        assert ChargingStation.make_name(3) == "station_3"
        assert BatterySwapStation.make_name(3) == "station_3"
        assert RefuelStation.make_name(3) == "station_3"
