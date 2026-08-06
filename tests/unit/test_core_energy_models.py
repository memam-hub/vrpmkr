"""Unit tests for evrpgen.core energy consumption and charging models."""

import pytest

from evrpgen import EnergyChargingModel, EnergyConsumptionModel
from evrpgen.core import SpeedUnit, TimeUnit

pytestmark = pytest.mark.unit


class TestEnergyConsumptionModel:
    def test_zero_speed_segment_consumes_nothing(self) -> None:
        m = EnergyConsumptionModel()
        assert m.consumed_soc_per_trip([(0.0, 1.0)], mass_load=500.0) == 0.0

    def test_zero_time_segment_consumes_nothing(self) -> None:
        m = EnergyConsumptionModel()
        assert m.consumed_soc_per_trip([(20.0, 0.0)], mass_load=0.0) == 0.0

    def test_empty_trip_consumes_nothing(self) -> None:
        m = EnergyConsumptionModel()
        assert m.consumed_soc_per_trip([]) == 0.0

    def test_heavier_load_consumes_more(self) -> None:
        m = EnergyConsumptionModel()
        light = m.consumed_soc_per_trip([(10.0, 1.0)], mass_load=0.0)
        heavy = m.consumed_soc_per_trip([(10.0, 1.0)], mass_load=500.0)
        assert heavy > light

    def test_default_formula_pinned_value(self) -> None:
        # golden value for the default EnergyConsumptionModel() over a
        # single 10 m/s, 1h segment, no load -- pins the physics formula
        # itself, not just its monotonicity.
        m = EnergyConsumptionModel()
        assert m.consumed_soc_per_trip([(10.0, 1.0)], mass_load=0.0) == pytest.approx(
            0.17318310520939742
        )

    def test_multi_segment_trip_sums_each_segments_contribution(self) -> None:
        # a two-segment trip must equal the sum of what each segment would
        # consume on its own (same mass_load throughout) -- this is the
        # actual behavior _per_trip exists for (a piecewise driving-cycle
        # trip), which the old single-segment method could never represent.
        m = EnergyConsumptionModel()
        two_segment = m.consumed_soc_per_trip(
            [(10.0, 0.5), (20.0, 0.5)], mass_load=100.0
        )
        separately = m.consumed_soc_per_trip(
            [(10.0, 0.5)], mass_load=100.0
        ) + m.consumed_soc_per_trip([(20.0, 0.5)], mass_load=100.0)
        assert two_segment == pytest.approx(separately)

    def test_km_h_speed_unit_matches_equivalent_m_s(self) -> None:
        m = EnergyConsumptionModel()
        via_kmh = m.consumed_soc_per_trip(
            [(36.0, 1.0)], speed_unit=SpeedUnit.KM_H, mass_load=0.0
        )
        via_ms = m.consumed_soc_per_trip(
            [(10.0, 1.0)], mass_load=0.0
        )  # 36 km/h = 10 m/s
        assert via_kmh == pytest.approx(via_ms)

    def test_minutes_time_unit_matches_equivalent_hours(self) -> None:
        m = EnergyConsumptionModel()
        via_minutes = m.consumed_soc_per_trip(
            [(10.0, 60.0)], time_unit=TimeUnit.M, mass_load=0.0
        )
        via_hours = m.consumed_soc_per_trip([(10.0, 1.0)], mass_load=0.0)
        assert via_minutes == pytest.approx(via_hours)

    def test_seconds_time_unit_matches_equivalent_hours(self) -> None:
        m = EnergyConsumptionModel()
        via_seconds = m.consumed_soc_per_trip(
            [(10.0, 3_600.0)], time_unit=TimeUnit.S, mass_load=0.0
        )
        via_hours = m.consumed_soc_per_trip([(10.0, 1.0)], mass_load=0.0)
        assert via_seconds == pytest.approx(via_hours)

    def test_consumed_soc_per_trip_psg_matches_mass_conversion(self) -> None:
        m = EnergyConsumptionModel()
        nr_psg = 3
        segments = [(10.0, 0.5), (15.0, 0.5)]
        via_psg = m.consumed_soc_per_trip_psg(segments, nr_psg=nr_psg)
        via_mass = m.consumed_soc_per_trip(
            segments, mass_load=nr_psg * m.mass_passenger
        )
        assert via_psg == pytest.approx(via_mass)

    def test_consumed_soc_per_trip_psg_default_zero_passengers(self) -> None:
        m = EnergyConsumptionModel()
        segments = [(10.0, 1.0)]
        assert m.consumed_soc_per_trip_psg(segments) == pytest.approx(
            m.consumed_soc_per_trip(segments, mass_load=0.0)
        )

    def test_negative_segment_speed_raises(self) -> None:
        m = EnergyConsumptionModel()
        with pytest.raises(ValueError):
            m.consumed_soc_per_trip([(-1.0, 1.0)])

    def test_negative_segment_time_raises(self) -> None:
        m = EnergyConsumptionModel()
        with pytest.raises(ValueError):
            m.consumed_soc_per_trip([(1.0, -1.0)])

    def test_negative_mass_load_raises(self) -> None:
        m = EnergyConsumptionModel()
        with pytest.raises(ValueError):
            m.consumed_soc_per_trip([(10.0, 1.0)], mass_load=-1.0)

    def test_negative_nr_psg_raises(self) -> None:
        m = EnergyConsumptionModel()
        with pytest.raises(ValueError):
            m.consumed_soc_per_trip_psg([(10.0, 1.0)], nr_psg=-1)

    def test_to_dict_from_dict_round_trip(self) -> None:
        m = EnergyConsumptionModel(mass_no_load=5000.0, battery_capacity_kWh=100.0)
        m2 = EnergyConsumptionModel.from_dict(m.to_dict())
        assert m2.mass_no_load == m.mass_no_load
        assert m2.battery_capacity_kWh == m.battery_capacity_kWh
        segments = [(10.0, 1.0)]
        assert m2.consumed_soc_per_trip(segments, mass_load=100.0) == pytest.approx(
            m.consumed_soc_per_trip(segments, mass_load=100.0)
        )


class TestEnergyChargingModel:
    def test_requires_at_least_two_points(self) -> None:
        with pytest.raises(ValueError):
            EnergyChargingModel(pwl_charging_data=[(0.0, 0.0)])

    def test_requires_start_at_origin(self) -> None:
        with pytest.raises(ValueError):
            EnergyChargingModel(pwl_charging_data=[(1.0, 0.0), (2.0, 10.0)])

    def test_from_dict_requires_pwl_data(self) -> None:
        with pytest.raises(ValueError):
            EnergyChargingModel.from_dict({})

    def test_to_dict_from_dict_round_trip(self) -> None:
        m = EnergyChargingModel(
            pwl_charging_data=[(0.0, 0.0), (1.0, 20.0), (2.0, 30.0)]
        )
        m2 = EnergyChargingModel.from_dict(m.to_dict())
        assert m2.charging_time(0.2, 0.5) == pytest.approx(m.charging_time(0.2, 0.5))
