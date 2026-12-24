"""Unit tests for the typed node lookups of Network and request lookups of
ProblemScenario."""

import pytest

from vrpmkr import NodeType, ProblemScenario

pytestmark = pytest.mark.unit


def test_single_node_returns_the_creators_node(freight_scenario) -> None:
    network = freight_scenario.network
    assert network.single_node("depot_1").type == NodeType.final
    assert network.single_node("agent_1").type == NodeType.initial
    assert network.single_node("request_1").type == NodeType.freight


def test_single_node_rejects_a_passenger_request(passenger_scenario) -> None:
    with pytest.raises(TypeError):
        passenger_scenario.network.single_node("request_1")


def test_pickup_delivery_nodes_are_ordered(passenger_scenario) -> None:
    pickup, delivery = passenger_scenario.network.pickup_delivery_nodes("request_1")
    assert pickup.type == NodeType.pickup
    assert delivery.type == NodeType.delivery


def test_pickup_delivery_nodes_rejects_a_freight_request(freight_scenario) -> None:
    with pytest.raises(TypeError):
        freight_scenario.network.pickup_delivery_nodes("request_1")


def test_request_lookups_check_the_request_kind(
    passenger_scenario: ProblemScenario, freight_scenario: ProblemScenario
) -> None:
    passenger = passenger_scenario.passenger_request("request_1")
    freight = freight_scenario.freight_request("request_1")
    assert passenger is passenger_scenario.requests["request_1"]
    assert freight is freight_scenario.requests["request_1"]
    with pytest.raises(TypeError):
        passenger_scenario.freight_request("request_1")
    with pytest.raises(TypeError):
        freight_scenario.passenger_request("request_1")
