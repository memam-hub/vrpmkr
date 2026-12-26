"""Unit tests for the energy models."""

import pytest

from vrpmkr import EnergyChargingModel, EnergyConsumptionModel
from vrpmkr.core import SpeedUnit, TimeUnit

pytestmark = pytest.mark.unit

MODEL = EnergyConsumptionModel()
HOUR_AT_10_M_S = 0.17318310520939742  # share of the battery, without load


class TestEnergyConsumptionModel:
    @pytest.mark.parametrize("trip", [[], [(0.0, 1.0)], [(20.0, 0.0)]])
    def test_standing_still_consumes_nothing(self, trip) -> None:
        assert MODEL.consumed_soc_per_trip(trip, mass_load=500.0) == 0.0

    @pytest.mark.parametrize(
        ("segment", "units"),
        [
            ((10.0, 1.0), {}),
            ((36.0, 1.0), {"speed_unit": SpeedUnit.KM_H}),
            ((10.0, 60.0), {"time_unit": TimeUnit.M}),
            ((10.0, 3_600.0), {"time_unit": TimeUnit.S}),
        ],
        ids=["m/s and h", "km/h", "min", "s"],
    )
    def test_same_trip_in_all_units(self, segment, units) -> None:
        found = MODEL.consumed_soc_per_trip([segment], mass_load=0.0, **units)
        assert found == pytest.approx(HOUR_AT_10_M_S)

    def test_heavier_load_consumes_more(self) -> None:
        light, heavy = (
            MODEL.consumed_soc_per_trip([(10.0, 1.0)], mass_load=load)
            for load in (0.0, 500.0)
        )
        assert heavy > light

    def test_segments_add_up(self) -> None:
        segments = [(10.0, 0.5), (20.0, 0.5)]
        together = MODEL.consumed_soc_per_trip(segments, mass_load=100.0)
        assert together == pytest.approx(
            sum(MODEL.consumed_soc_per_trip([s], mass_load=100.0) for s in segments)
        )

    @pytest.mark.parametrize("passengers", [0, 3])
    def test_passengers_count_with_their_mass(self, passengers) -> None:
        trip = [(10.0, 0.5), (15.0, 0.5)]
        mass = passengers * MODEL.mass_passenger
        assert MODEL.consumed_soc_per_trip_psg(
            trip, nr_psg=passengers
        ) == pytest.approx(MODEL.consumed_soc_per_trip(trip, mass_load=mass))

    @pytest.mark.parametrize(
        ("segment", "load"),
        [((-1.0, 1.0), 0.0), ((1.0, -1.0), 0.0), ((1.0, 1.0), -1.0)],
    )
    def test_negative_values_raise(self, segment, load) -> None:
        with pytest.raises(ValueError):
            MODEL.consumed_soc_per_trip([segment], mass_load=load)

    def test_negative_number_of_passengers_raises(self) -> None:
        with pytest.raises(ValueError):
            MODEL.consumed_soc_per_trip_psg([(10.0, 1.0)], nr_psg=-1)

    def test_dict_round_trip(self) -> None:
        model = EnergyConsumptionModel(mass_no_load=5000.0, battery_capacity_kWh=100.0)
        assert EnergyConsumptionModel.from_dict(model.to_dict()) == model


class TestEnergyChargingModel:
    @pytest.mark.parametrize("points", [[(0.0, 0.0)], [(1.0, 0.0), (2.0, 10.0)]])
    def test_curve_needs_two_points_and_starts_at_zero(self, points) -> None:
        with pytest.raises(ValueError):
            EnergyChargingModel(pwl_charging_data=points)

    def test_data_without_a_curve_raises(self) -> None:
        with pytest.raises(ValueError):
            EnergyChargingModel.from_dict({})

    def test_dict_round_trip(self) -> None:
        model = EnergyChargingModel(
            pwl_charging_data=[(0.0, 0.0), (1.0, 20.0), (2.0, 30.0)]
        )
        loaded = EnergyChargingModel.from_dict(model.to_dict())
        assert loaded.charging_time(0.2, 0.5) == model.charging_time(0.2, 0.5)
