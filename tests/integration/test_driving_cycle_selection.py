"""Integration tests: driving cycle default selection and overrides."""

import pytest

from evrpgen import (
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)
from evrpgen.network import DrivingCycle, NodeType

pytestmark = pytest.mark.integration


def test_default_profile_is_urban_for_passenger_context(maker) -> None:
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=ProblemContext.DARP,
    )
    net = instance.scenario.network
    a_name = next(iter(instance.scenario.agents))
    r_name = next(iter(instance.scenario.requests))
    r_nodes = net.node_by_creator[r_name]
    p_node = next(n for n in r_nodes if n.type == NodeType.pickup)
    a_node = net.node_by_creator[a_name]
    dist = net.dist(a_node.name, p_node.name)
    expected = DrivingCycle.cadc_urban().time_from_dist(dist)
    assert net.time(a_node.name, p_node.name) == pytest.approx(expected)


def test_default_cycle_is_cadc_freight_for_freight_context(maker) -> None:
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=ProblemContext.VRPB,
    )
    net = instance.scenario.network
    a_name = next(iter(instance.scenario.agents))
    r_name = next(iter(instance.scenario.requests))
    s_node = net.node_by_creator[r_name]
    a_node = net.node_by_creator[a_name]
    dist = net.dist(a_node.name, s_node.name)
    expected = DrivingCycle.cadc_freight().time_from_dist(dist)
    assert net.time(a_node.name, s_node.name) == pytest.approx(expected)


def test_explicit_driving_cycle_override_is_honored(maker) -> None:
    speed = 8.0
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=ProblemContext.VRPB,
        driving_cycle=DrivingCycle.constant(speed),
    )
    net = instance.scenario.network
    a_name = next(iter(instance.scenario.agents))
    r_name = next(iter(instance.scenario.requests))
    s_node = net.node_by_creator[r_name]
    a_node = net.node_by_creator[a_name]
    dist = net.dist(a_node.name, s_node.name)
    expected = (dist / speed) / 60.0
    assert net.time(a_node.name, s_node.name) == pytest.approx(expected)
