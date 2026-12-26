"""
Unit tests for the parts of the constructive heuristic that serve a request and return
to the depot without charging, on scenarios without stations.
"""

import pytest
from conftest import ORIGIN, make_empty_journey, make_scenario

from vrpmkr import (
    FreightAgent,
    FreightRequest,
    NodeType,
    PassengerAgent,
    PassengerRequest,
    ProblemContext,
    ProblemScenario,
)
from vrpmkr.solvers.constructive import _RouteBuilder

pytestmark = pytest.mark.unit
BOTH_KINDS = pytest.mark.parametrize("kind", ["passenger", "freight"])


def _scenario(kind: str, *, soc: float = 1.0, soc_min: float = 0.0) -> ProblemScenario:
    """One request 1 km from the depot, and one agent."""
    battery = {"soc_beg": soc, "soc_min": soc_min}
    if kind == "freight":
        stop = FreightRequest(
            location=(1_000.0, 0.0),
            node_idx=0,
            load_pickup=200.0,
            service_time_pickup=5.0,
            tw_early=0.0,
            tw_late=200.0,
        )
        return make_scenario(
            ProblemContext.VRPB, [FreightAgent(**ORIGIN, **battery)], [stop]
        )
    ride = PassengerRequest(
        pickup_location=(1_000.0, 0.0),
        delivery_location=(2_000.0, 0.0),
        pickup_node_idx=0,
        delivery_node_idx=0,
        load_psg=2,
        tw_pickup_early=0.0,
        tw_pickup_late=60.0,
        tw_delivery_early=60.0,
        tw_delivery_late=180.0,
    )
    return make_scenario(
        ProblemContext.DARP, [PassengerAgent(**ORIGIN, **battery)], [ride]
    )


def _builder(scenario: ProblemScenario) -> _RouteBuilder:
    journey = make_empty_journey(scenario, "agent_1")
    return _RouteBuilder(scenario=scenario, agent_journeys={"agent_1": journey})


def _soc_after(kind: str, scenario: ProblemScenario) -> tuple[str, float] | None:
    """Last node and state of charge after serving the request, starting empty."""
    builder = _builder(scenario)
    soc = scenario.agents["agent_1"].soc_beg
    if kind == "freight":
        return builder._soc_after_freight_stop("agent_1", "a_1", soc, 0.0, "request_1")
    return builder._soc_after_passenger_request("agent_1", "a_1", soc, "request_1")


def _returns(kind: str, scenario: ProblemScenario) -> bool:
    """Whether the agent can serve the request and then reach the depot."""
    builder = _builder(scenario)
    soc = scenario.agents["agent_1"].soc_beg
    hub = scenario.network.single_node("depot_1").name
    if kind == "freight":
        return builder._can_do_freight_stop_then_reach_hub(
            "agent_1", "a_1", soc, 0.0, "request_1", hub
        )
    return builder._can_do_request_then_reach_hub(
        "agent_1", "a_1", soc, "request_1", hub
    )


@BOTH_KINDS
def test_serving_a_request_uses_energy(kind) -> None:
    scenario = _scenario(kind)
    found = _soc_after(kind, scenario)
    assert found is not None
    name, soc = found
    last = NodeType.freight if kind == "freight" else NodeType.delivery
    assert scenario.network.node(name).type == last
    assert 0.0 < soc < 1.0
    assert _returns(kind, scenario)


@BOTH_KINDS
def test_request_cannot_be_served_at_the_minimum_charge(kind) -> None:
    scenario = _scenario(kind, soc=0.25, soc_min=0.25)
    assert _soc_after(kind, scenario) is None
    assert not _returns(kind, scenario)


@BOTH_KINDS
def test_charge_has_to_last_until_the_depot(kind) -> None:
    scenario = _scenario(kind)
    _, soc = _soc_after(kind, scenario)
    scenario.agents["agent_1"].soc_min = soc  # enough for the request, but no further
    assert _soc_after(kind, scenario) is not None
    assert not _returns(kind, scenario)


@BOTH_KINDS
def test_request_has_to_fit_into_the_agent(kind) -> None:
    scenario = _scenario(kind)
    scenario.agents["agent_1"].load_model.max_load = 1.0
    assert not _builder(scenario)._insert_before_hub("agent_1", "request_1")
    if kind == "freight":
        assert _soc_after(kind, scenario) is None
        assert not _returns(kind, scenario)


def test_agent_cannot_deliver_what_it_does_not_carry() -> None:
    scenario = _scenario("freight")
    scenario.freight_request("request_1").load_delivery = 50.0
    assert _soc_after("freight", scenario) is None


@BOTH_KINDS
def test_feasible_insert_adds_the_request(kind) -> None:
    builder = _builder(_scenario(kind))
    assert builder._insert_before_hub("agent_1", "request_1")
    assert builder.agent_journeys["agent_1"].assigned_requests == ["request_1"]


@BOTH_KINDS
def test_infeasible_insert_leaves_journey_unchanged(kind) -> None:
    builder = _builder(_scenario(kind, soc=0.25, soc_min=0.25))
    before = builder.agent_journeys["agent_1"].to_dict()
    assert not builder._insert_before_hub("agent_1", "request_1")
    assert builder.agent_journeys["agent_1"].to_dict() == before
