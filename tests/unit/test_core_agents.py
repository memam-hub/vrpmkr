"""Unit tests for evrpgen.core agent classes."""

import pytest

from evrpgen import (
    AgentKind,
    EnergyConsumptionModel,
    FreightAgent,
    LoadCapacityModel,
    PassengerAgent,
    registry,
)

pytestmark = pytest.mark.unit


class TestPassengerAgentDefaults:
    def test_default_preset(self) -> None:
        a = PassengerAgent(location=(0.0, 0.0), node_idx=0)
        assert a.load_model.max_load == 6.0
        assert a.load_model.min_load == 0.0
        assert a.battery_capacity_kWh == 77.0
        assert a.mass_no_load == 2500.0
        assert a.max_drive_time_h == 8.0
        assert a.KIND == AgentKind.PASSENGER
        assert a.LOAD_UNIT_LABEL == "passengers"

    def test_depot_name_and_max_drive_time_stored(self) -> None:
        a = PassengerAgent(
            location=(1.0, 2.0),
            node_idx=3,
            depot_name="depot_9",
            max_drive_time_h=6.0,
        )
        assert a.depot_name == "depot_9"
        assert a.max_drive_time_h == 6.0


class TestFreightAgentDefaults:
    def test_default_preset(self) -> None:
        a = FreightAgent(location=(0.0, 0.0), node_idx=0)
        assert a.load_model.max_load == 1_200.0
        assert a.battery_capacity_kWh == 120.0
        assert a.mass_no_load == 3000.0
        assert a.KIND == AgentKind.FREIGHT
        assert a.LOAD_UNIT_LABEL == "kg"

    def test_load_model_override(self) -> None:
        custom = LoadCapacityModel(min_load=0.0, max_load=500.0)
        a = FreightAgent(location=(0.0, 0.0), node_idx=0, load_model_in=custom)
        assert a.load_model.max_load == 500.0

    def test_discharge_model_override(self) -> None:
        custom = EnergyConsumptionModel(mass_no_load=9000.0, battery_capacity_kWh=300.0)
        a = FreightAgent(location=(0.0, 0.0), node_idx=0, discharge_model_in=custom)
        assert a.discharge_model.mass_no_load == 9000.0
        # mass/battery fields are kept in sync with the (overriding) discharge model
        assert a.mass_no_load == 9000.0
        assert a.battery_capacity_kWh == 300.0


class TestAgentSerialization:
    def test_passenger_round_trip(self) -> None:
        a = PassengerAgent(location=(1.0, 2.0), node_idx=3, depot_name="depot_1")
        data = a.to_dict()
        assert data["kind"] == AgentKind.PASSENGER
        assert data["agent_type"] == PassengerAgent.AGENT_TYPE
        a2 = registry.agent_from_dict(data)
        assert isinstance(a2, PassengerAgent)
        assert a2.depot_name == "depot_1"
        assert a2.load_model.max_load == a.load_model.max_load
        assert a2.discharge_model.mass_no_load == a.discharge_model.mass_no_load

    def test_freight_round_trip(self) -> None:
        a = FreightAgent(location=(1.0, 2.0), node_idx=3, depot_name="depot_2")
        data = a.to_dict()
        assert data["kind"] == AgentKind.FREIGHT
        assert data["agent_type"] == FreightAgent.AGENT_TYPE
        a2 = registry.agent_from_dict(data)
        assert isinstance(a2, FreightAgent)
        assert a2.load_model.max_load == a.load_model.max_load

    def test_dispatch_is_driven_by_agent_type_not_which_class_is_called(self) -> None:
        # registry.agent_from_dict dispatches purely off the "agent_type" key,
        # regardless of which concrete class's to_dict() produced the data.
        a = FreightAgent(location=(0.0, 0.0), node_idx=0)
        a2 = registry.agent_from_dict(a.to_dict())
        assert isinstance(a2, FreightAgent)

    def test_unknown_agent_type_raises_clear_error(self) -> None:
        data = PassengerAgent(location=(0.0, 0.0), node_idx=0).to_dict()
        data["agent_type"] = "totally_unregistered_type"
        with pytest.raises(registry.UnknownAgentTypeError):
            registry.agent_from_dict(data)


class TestAgentValidation:
    def test_negative_max_drive_time_raises(self) -> None:
        with pytest.raises(ValueError):
            PassengerAgent(location=(0.0, 0.0), node_idx=0, max_drive_time_h=-1.0)

    def test_soc_min_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError):
            PassengerAgent(location=(0.0, 0.0), node_idx=0, soc_min=1.5)

    def test_make_name(self) -> None:
        assert PassengerAgent.make_name(2) == "agent_2"
