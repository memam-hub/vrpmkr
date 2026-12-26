"""Unit tests for vrpmkr.registry: finding the class of an agent or station."""

import pytest
from conftest import ORIGIN

from vrpmkr import (
    BatterySwapStation,
    ChargingStation,
    FreightAgent,
    PassengerAgent,
    RefuelStation,
    registry,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("resolve", "name", "expected"),
    [
        (registry.resolve_agent_class, "passenger_default", PassengerAgent),
        (registry.resolve_agent_class, "freight_default", FreightAgent),
        (registry.resolve_station_class, "charging", ChargingStation),
        (registry.resolve_station_class, "battery_swap", BatterySwapStation),
        (registry.resolve_station_class, "refuel", RefuelStation),
    ],
)
def test_built_in_classes_are_found(resolve, name, expected) -> None:
    assert resolve(name) is expected


@pytest.mark.parametrize(
    ("resolve", "error"),
    [
        (registry.resolve_agent_class, registry.UnknownAgentTypeError),
        (registry.resolve_station_class, registry.UnknownStationTypeError),
    ],
)
def test_unknown_name_raises(resolve, error) -> None:
    with pytest.raises(error):
        resolve("nonexistent")


def test_own_classes_come_before_the_built_in_ones() -> None:
    class OwnAgent:
        pass

    own = {"freight_default": OwnAgent, "own": OwnAgent}
    assert registry.resolve_agent_class("freight_default", own) is OwnAgent
    assert registry.resolve_agent_class("own", own) is OwnAgent
    assert registry.resolve_agent_class("passenger_default", own) is PassengerAgent


def test_data_without_a_type_gets_the_default_class() -> None:
    agent, station = PassengerAgent(**ORIGIN).to_dict(), ChargingStation(**ORIGIN)
    del agent["agent_type"]
    assert type(registry.agent_from_dict(agent)) is PassengerAgent
    data = station.to_dict()
    del data["station_type"]
    assert type(registry.station_from_dict(data)) is ChargingStation


def test_data_with_an_unknown_type_raises() -> None:
    data = PassengerAgent(**ORIGIN).to_dict() | {"agent_type": "nonexistent"}
    with pytest.raises(registry.UnknownAgentTypeError):
        registry.agent_from_dict(data)
