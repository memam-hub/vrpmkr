"""Unit tests for evrpgen.registry (built-in agent/station class resolution)."""

import pytest

from evrpgen import (
    BatterySwapStation,
    ChargingStation,
    FreightAgent,
    PassengerAgent,
    RefuelStation,
    registry,
)

pytestmark = pytest.mark.unit


class TestBuiltinRegistries:
    def test_builtin_agent_registry_has_both_defaults(self) -> None:
        assert registry.BUILTIN_AGENT_REGISTRY["passenger_default"] is PassengerAgent
        assert registry.BUILTIN_AGENT_REGISTRY["freight_default"] is FreightAgent

    def test_builtin_station_registry_has_all_three(self) -> None:
        assert registry.BUILTIN_STATION_REGISTRY["charging"] is ChargingStation
        assert registry.BUILTIN_STATION_REGISTRY["battery_swap"] is BatterySwapStation
        assert registry.BUILTIN_STATION_REGISTRY["refuel"] is RefuelStation


class TestResolveAgentClass:
    def test_resolves_builtin(self) -> None:
        assert registry.resolve_agent_class("freight_default") is FreightAgent

    def test_unknown_raises(self) -> None:
        with pytest.raises(registry.UnknownAgentTypeError):
            registry.resolve_agent_class("nonexistent")

    def test_extra_registry_checked_first(self) -> None:
        class FakeAgent:
            pass

        extra = {"freight_default": FakeAgent}
        assert registry.resolve_agent_class("freight_default", extra) is FakeAgent

    def test_extra_registry_extends_builtin(self) -> None:
        class CustomAgent:
            pass

        extra = {"my_custom": CustomAgent}
        assert registry.resolve_agent_class("my_custom", extra) is CustomAgent
        # built-ins still resolve even with an extra registry present
        assert registry.resolve_agent_class("freight_default", extra) is FreightAgent


class TestResolveStationClass:
    def test_resolves_builtin(self) -> None:
        assert registry.resolve_station_class("battery_swap") is BatterySwapStation

    def test_unknown_raises(self) -> None:
        with pytest.raises(registry.UnknownStationTypeError):
            registry.resolve_station_class("nonexistent")


class TestAgentFromDict:
    def test_dispatches_to_correct_class(self) -> None:
        a = FreightAgent(location=(0.0, 0.0), node_idx=0)
        a2 = registry.agent_from_dict(a.to_dict())
        assert isinstance(a2, FreightAgent)

    def test_missing_agent_type_defaults_to_passenger(self) -> None:
        a = PassengerAgent(location=(0.0, 0.0), node_idx=0)
        data = a.to_dict()
        del data["agent_type"]
        a2 = registry.agent_from_dict(data)
        assert isinstance(a2, PassengerAgent)


class TestStationFromDict:
    def test_dispatches_to_correct_class(self) -> None:
        s = RefuelStation(location=(0.0, 0.0), node_idx=0)
        s2 = registry.station_from_dict(s.to_dict())
        assert isinstance(s2, RefuelStation)

    def test_missing_station_type_defaults_to_charging(self) -> None:
        s = ChargingStation(location=(0.0, 0.0), node_idx=0)
        data = s.to_dict()
        del data["station_type"]
        s2 = registry.station_from_dict(data)
        assert isinstance(s2, ChargingStation)
