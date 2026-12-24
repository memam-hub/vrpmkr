"""
Unit tests for the zero-CS heuristic internals: the hub-round-trip
fallback tier used when no charging station is reachable (or none exist at
all) -- _soc_after_passenger_request, _soc_after_freight_stop,
_can_do_request_then_reach_hub, _can_do_freight_stop_then_reach_hub,
_insert_request_before_hub, _insert_freight_stop_before_hub. All curated
against hand-built, zero-station scenarios (stations={}), matching how a
genuinely zero-CS scenario looks.
"""

import pytest

from vrpmkr import (
    BaseJourney,
    DepotNode,
    FinalSolutionNode,
    FreightAgent,
    FreightRequest,
    InitialSolutionNode,
    PassengerAgent,
    PassengerRequest,
    ProblemContext,
    ProblemScenario,
    ProblemSolution,
    ScenarioArrival,
    ScenarioSize,
    ScenarioSpec,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)
from vrpmkr.network import DrivingCycle, Network, NodeType

pytestmark = pytest.mark.unit


def _spec(context: ProblemContext) -> ScenarioSpec:
    return ScenarioSpec(
        size=ScenarioSize.XS,
        type=ScenarioType.RANDOM,
        arrival=ScenarioArrival.INCREASING,
        timing=ScenarioTiming.LOOSE,
        stress=ScenarioStress.NORMAL,
        index=1,
        seed=1,
        context=context,
    )


def _zero_cs_passenger_scenario(*, soc_beg=1.0, soc_min=0.25) -> ProblemScenario:
    """A hand-built, zero-station (stations={}) DARP scenario."""
    depots = {"depot_1": DepotNode(location=(0.0, 0.0), node_idx=0)}
    agents = {
        "agent_1": PassengerAgent(
            location=(0.0, 0.0),
            node_idx=0,
            depot_name="depot_1",
            soc_beg=soc_beg,
            soc_min=soc_min,
        ),
    }
    requests = {
        "request_1": PassengerRequest(
            pickup_location=(1_000.0, 0.0),
            delivery_location=(2_000.0, 0.0),
            pickup_node_idx=0,
            delivery_node_idx=0,
            load_psg=2,
            tw_pickup_early=0.0,
            tw_pickup_late=60.0,
            tw_delivery_early=60.0,
            tw_delivery_late=180.0,
        ),
    }
    stations: dict = {}
    network = Network.from_data(
        agents,
        requests,
        stations,
        depots,
        nr_duplicates=0,
        driving_cycle=DrivingCycle.cadc_urban(),
    )
    spec = _spec(ProblemContext.DARP)
    return ProblemScenario(
        spec=spec,
        agents=agents,
        requests=requests,
        stations=stations,
        depots=depots,
        nr_duplicates=0,
        network=network,
        generation_data=spec.to_dict(),
    )


def _zero_cs_freight_scenario(*, soc_beg=1.0, soc_min=0.25) -> ProblemScenario:
    """A hand-built, zero-station (stations={}) VRPB scenario."""
    depots = {"depot_1": DepotNode(location=(0.0, 0.0), node_idx=0)}
    agents = {
        "agent_1": FreightAgent(
            location=(0.0, 0.0),
            node_idx=0,
            depot_name="depot_1",
            soc_beg=soc_beg,
            soc_min=soc_min,
        ),
    }
    requests = {
        "request_1": FreightRequest(
            location=(1_000.0, 0.0),
            node_idx=0,
            load_pickup=200.0,
            service_time_pickup=5.0,
            tw_early=0.0,
            tw_late=200.0,
        ),
    }
    stations: dict = {}
    network = Network.from_data(
        agents,
        requests,
        stations,
        depots,
        nr_duplicates=0,
        driving_cycle=DrivingCycle.cadc_freight(),
    )
    spec = _spec(ProblemContext.VRPB)
    return ProblemScenario(
        spec=spec,
        agents=agents,
        requests=requests,
        stations=stations,
        depots=depots,
        nr_duplicates=0,
        network=network,
        generation_data=spec.to_dict(),
    )


def _dummy_journey(scenario, agent_name):
    agent = scenario.agents[agent_name]
    a_node = scenario.network.node_by_creator[agent_name]
    start = InitialSolutionNode(
        name=a_node.name,
        type=NodeType.initial,
        location=a_node.location,
        t_arr=0.0,
        t_dep=0.0,
        load_arr=0.0,
        load_dep=0.0,
        soc_arr=agent.soc_beg,
        soc_dep=agent.soc_beg,
    )
    journey = BaseJourney.new(scenario, agent_name, [start])
    hub = scenario.network.node_by_creator[agent.depot_name]
    journey._append(
        FinalSolutionNode(name=hub.name, type=NodeType.final, location=hub.location)
    )
    return journey


def _solution(scenario) -> ProblemSolution:
    journey = _dummy_journey(scenario, "agent_1")
    return ProblemSolution(scenario=scenario, agent_journeys={"agent_1": journey})


class TestSocAfterPassengerRequest:
    def test_succeeds_with_ample_battery(self) -> None:
        scenario = _zero_cs_passenger_scenario(soc_beg=1.0, soc_min=0.0)
        solution = _solution(scenario)
        a_node = scenario.network.node_by_creator["agent_1"].name
        result = solution._soc_after_passenger_request(
            "agent_1", a_node, 1.0, "request_1"
        )
        assert result is not None
        d_name, soc_after = result
        assert soc_after < 1.0  # energy was actually consumed
        assert d_name == next(
            n.name
            for n in scenario.network.node_by_creator["request_1"]
            if n.type == NodeType.delivery
        )

    def test_fails_when_starting_at_soc_min(self) -> None:
        # any nonzero consumption immediately violates soc_min -- a
        # deterministic way to force the infeasible branch without needing
        # to manually use the exact energy formula
        scenario = _zero_cs_passenger_scenario(soc_beg=0.25, soc_min=0.25)
        solution = _solution(scenario)
        a_node = scenario.network.node_by_creator["agent_1"].name
        result = solution._soc_after_passenger_request(
            "agent_1", a_node, 0.25, "request_1"
        )
        assert result is None


class TestSocAfterFreightStop:
    def test_succeeds_with_ample_battery(self) -> None:
        scenario = _zero_cs_freight_scenario(soc_beg=1.0, soc_min=0.0)
        solution = _solution(scenario)
        a_node = scenario.network.node_by_creator["agent_1"].name
        result = solution._soc_after_freight_stop(
            "agent_1", a_node, 1.0, 0.0, "request_1"
        )
        assert result is not None
        _, soc_after = result
        assert soc_after < 1.0

    def test_fails_when_starting_at_soc_min(self) -> None:
        scenario = _zero_cs_freight_scenario(soc_beg=0.25, soc_min=0.25)
        solution = _solution(scenario)
        a_node = scenario.network.node_by_creator["agent_1"].name
        result = solution._soc_after_freight_stop(
            "agent_1", a_node, 0.25, 0.0, "request_1"
        )
        assert result is None

    def test_fails_when_delivering_more_than_currently_carried(self) -> None:
        scenario = _zero_cs_freight_scenario(soc_beg=1.0, soc_min=0.0)
        # VRPB request_1 is pickup-only (load_delivery=0), so force a
        # delivery-ordering violation by pretending it needs a delivery
        # amount exceeding what's carried.
        scenario.requests["request_1"].load_delivery = 50.0
        solution = _solution(scenario)
        a_node = scenario.network.node_by_creator["agent_1"].name
        result = solution._soc_after_freight_stop(
            "agent_1",
            a_node,
            1.0,
            0.0,
            "request_1",  # load_beg=0 < load_delivery=50
        )
        assert result is None

    def test_fails_when_resulting_load_exceeds_capacity(self) -> None:
        scenario = _zero_cs_freight_scenario(soc_beg=1.0, soc_min=0.0)
        scenario.agents["agent_1"].load_model.max_load = 100.0  # request needs 200
        solution = _solution(scenario)
        a_node = scenario.network.node_by_creator["agent_1"].name
        result = solution._soc_after_freight_stop(
            "agent_1", a_node, 1.0, 0.0, "request_1"
        )
        assert result is None


class TestCanDoRequestThenReachHub:
    def test_true_with_ample_battery(self) -> None:
        scenario = _zero_cs_passenger_scenario(soc_beg=1.0, soc_min=0.0)
        solution = _solution(scenario)
        a_node = scenario.network.node_by_creator["agent_1"].name
        hub = scenario.network.node_by_creator["depot_1"].name
        assert solution._can_do_request_then_reach_hub(
            "agent_1", a_node, 1.0, "request_1", hub
        )

    def test_false_when_starting_at_soc_min(self) -> None:
        scenario = _zero_cs_passenger_scenario(soc_beg=0.25, soc_min=0.25)
        solution = _solution(scenario)
        a_node = scenario.network.node_by_creator["agent_1"].name
        hub = scenario.network.node_by_creator["depot_1"].name
        assert not solution._can_do_request_then_reach_hub(
            "agent_1", a_node, 0.25, "request_1", hub
        )

    def test_false_when_hub_unreachable_after_serving_request(self) -> None:
        # enough charge for the request itself, but not enough left to
        # reach back to the hub afterwards
        scenario = _zero_cs_passenger_scenario(soc_beg=1.0, soc_min=0.0)
        solution = _solution(scenario)
        a_node = scenario.network.node_by_creator["agent_1"].name
        hub = scenario.network.node_by_creator["depot_1"].name
        _d_name, soc_after_request = solution._soc_after_passenger_request(
            "agent_1", a_node, 1.0, "request_1"
        )
        # starting the *hub-reachability* check itself right at the floor
        # (soc_min=soc_after_request) guarantees the return trip fails
        scenario.agents["agent_1"].soc_min = soc_after_request
        assert not solution._can_do_request_then_reach_hub(
            "agent_1", a_node, 1.0, "request_1", hub
        )


class TestCanDoFreightStopThenReachHub:
    def test_true_with_ample_battery(self) -> None:
        scenario = _zero_cs_freight_scenario(soc_beg=1.0, soc_min=0.0)
        solution = _solution(scenario)
        a_node = scenario.network.node_by_creator["agent_1"].name
        hub = scenario.network.node_by_creator["depot_1"].name
        assert solution._can_do_freight_stop_then_reach_hub(
            "agent_1", a_node, 1.0, 0.0, "request_1", hub
        )

    def test_false_when_starting_at_soc_min(self) -> None:
        scenario = _zero_cs_freight_scenario(soc_beg=0.25, soc_min=0.25)
        solution = _solution(scenario)
        a_node = scenario.network.node_by_creator["agent_1"].name
        hub = scenario.network.node_by_creator["depot_1"].name
        assert not solution._can_do_freight_stop_then_reach_hub(
            "agent_1", a_node, 0.25, 0.0, "request_1", hub
        )

    def test_false_when_capacity_exceeded(self) -> None:
        scenario = _zero_cs_freight_scenario(soc_beg=1.0, soc_min=0.0)
        scenario.agents["agent_1"].load_model.max_load = 100.0
        solution = _solution(scenario)
        a_node = scenario.network.node_by_creator["agent_1"].name
        hub = scenario.network.node_by_creator["depot_1"].name
        assert not solution._can_do_freight_stop_then_reach_hub(
            "agent_1", a_node, 1.0, 0.0, "request_1", hub
        )


class TestInsertRequestBeforeHub:
    def test_succeeds_and_journey_gains_the_request(self) -> None:
        scenario = _zero_cs_passenger_scenario(soc_beg=1.0, soc_min=0.0)
        solution = _solution(scenario)
        assert solution.agent_journeys["agent_1"].is_unused
        ok = solution._insert_request_before_hub("agent_1", "request_1")
        assert ok is True
        assert "request_1" in solution.agent_journeys["agent_1"].assigned_requests

    def test_infeasible_insert_leaves_journey_unchanged(self):
        scenario = _zero_cs_passenger_scenario(soc_beg=0.25, soc_min=0.25)
        solution = _solution(scenario)
        ok = solution._insert_request_before_hub("agent_1", "request_1")
        assert ok is False
        assert solution.agent_journeys["agent_1"].is_unused


class TestInsertFreightStopBeforeHub:
    def test_succeeds_and_journey_gains_the_stop(self) -> None:
        scenario = _zero_cs_freight_scenario(soc_beg=1.0, soc_min=0.0)
        solution = _solution(scenario)
        assert solution.agent_journeys["agent_1"].is_unused
        ok = solution._insert_freight_stop_before_hub("agent_1", "request_1")
        assert ok is True
        assert "request_1" in solution.agent_journeys["agent_1"].assigned_requests

    def test_infeasible_insert_leaves_journey_unchanged(self) -> None:
        scenario = _zero_cs_freight_scenario(soc_beg=0.25, soc_min=0.25)
        solution = _solution(scenario)
        ok = solution._insert_freight_stop_before_hub("agent_1", "request_1")
        assert ok is False
        assert solution.agent_journeys["agent_1"].is_unused
