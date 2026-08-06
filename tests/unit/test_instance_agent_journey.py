"""
Unit tests for BaseJourney/PassengerJourney/FreightJourney's low-level
route-mutation methods. Built directly against the hand-crafted
`passenger_scenario`/`freight_scenario` fixtures (see conftest.py),
not via InstanceMaker, so that specific feasible (and infeasible)
conditions can be deterministically constructed.
"""

import pytest

from evrpgen import JourneyFeasibilityError, RequestSolutionNode, StationSolutionNode
from evrpgen.network import NodeType

pytestmark = pytest.mark.unit


class TestInsertRequestPassenger:
    def test_insert_feasible_request_succeeds_and_propagates(
        self, passenger_scenario, dummy_journey_factory
    ) -> None:
        journey = dummy_journey_factory(passenger_scenario, "agent_1")
        r_nodes = passenger_scenario.network.node_by_creator["request_1"]
        p_node = next(n for n in r_nodes if n.type == NodeType.pickup)
        d_node = next(n for n in r_nodes if n.type == NodeType.delivery)
        ok = journey._insert_request(
            RequestSolutionNode(
                name=p_node.name,
                type=NodeType.pickup,
                location=p_node.location,
                request_name="request_1",
            ),
            RequestSolutionNode(
                name=d_node.name,
                type=NodeType.delivery,
                location=d_node.location,
                request_name="request_1",
            ),
            -1,
            -1,
        )
        assert ok is True
        assert "request_1" in journey.assigned_requests
        assert not journey.is_unused

    def test_insert_already_present_request_raises(
        self, passenger_scenario, dummy_journey_factory
    ):
        journey = dummy_journey_factory(passenger_scenario, "agent_1")
        r_nodes = passenger_scenario.network.node_by_creator["request_1"]
        p_node = next(n for n in r_nodes if n.type == NodeType.pickup)
        d_node = next(n for n in r_nodes if n.type == NodeType.delivery)
        args = (
            RequestSolutionNode(
                name=p_node.name,
                type=NodeType.pickup,
                location=p_node.location,
                request_name="request_1",
            ),
            RequestSolutionNode(
                name=d_node.name,
                type=NodeType.delivery,
                location=d_node.location,
                request_name="request_1",
            ),
            -1,
            -1,
        )
        journey._insert_request(*args)
        with pytest.raises(JourneyFeasibilityError):
            journey._insert_request(*args)

    def test_insert_exceeding_max_drive_time_returns_false_not_raise(
        self, passenger_scenario, dummy_journey_factory
    ):
        agent = passenger_scenario.agents["agent_1"]
        agent.max_drive_time_h = 0.001  # ~4 seconds: nothing can fit
        journey = dummy_journey_factory(passenger_scenario, "agent_1")
        r_nodes = passenger_scenario.network.node_by_creator["request_1"]
        p_node = next(n for n in r_nodes if n.type == NodeType.pickup)
        d_node = next(n for n in r_nodes if n.type == NodeType.delivery)
        ok = journey._insert_request(
            RequestSolutionNode(
                name=p_node.name,
                type=NodeType.pickup,
                location=p_node.location,
                request_name="request_1",
            ),
            RequestSolutionNode(
                name=d_node.name,
                type=NodeType.delivery,
                location=d_node.location,
                request_name="request_1",
            ),
            -1,
            -1,
        )
        assert ok is False


class TestInsertFreightStop:
    def test_insert_feasible_stop_succeeds_and_propagates(
        self, freight_scenario, dummy_journey_factory
    ):
        journey = dummy_journey_factory(freight_scenario, "agent_1")
        s_node = freight_scenario.network.node_by_creator["request_1"]
        ok = journey._insert_freight_stop(
            RequestSolutionNode(
                name=s_node.name,
                type=NodeType.freight,
                location=s_node.location,
                request_name="request_1",
            ),
            -1,
        )
        assert ok is True
        assert "request_1" in journey.assigned_requests
        # load accumulated: VRPB pickup-only request increases carried load
        assert journey.node(-2).load_dep == pytest.approx(200.0)

    def test_insert_exceeding_capacity_returns_false(
        self, freight_scenario, dummy_journey_factory
    ):
        agent = freight_scenario.agents["agent_1"]
        agent.load_model.max_load = 100.0  # request_1 picks up 200 kg: too much
        journey = dummy_journey_factory(freight_scenario, "agent_1")
        s_node = freight_scenario.network.node_by_creator["request_1"]
        ok = journey._insert_freight_stop(
            RequestSolutionNode(
                name=s_node.name,
                type=NodeType.freight,
                location=s_node.location,
                request_name="request_1",
            ),
            -1,
        )
        assert ok is False


class TestInsertStationAndRemove:
    def test_insert_station_succeeds(
        self, passenger_scenario, dummy_journey_factory
    ) -> None:
        journey = dummy_journey_factory(passenger_scenario, "agent_1")
        cs_node = passenger_scenario.network.node_by_creator["station_1"]
        ok = journey._insert_station(
            StationSolutionNode(
                name=cs_node.name,
                type=NodeType.station,
                location=cs_node.location,
                cs_name="station_1",
            ),
            -1,
        )
        assert ok is True
        # visited_stations tracks the specific (possibly-duplicate) node name that
        # was actually visited, not the abstract physical station id.
        assert cs_node.name in journey.visited_stations

    def test_remove_station_reverts_state(
        self, passenger_scenario, dummy_journey_factory
    ):
        journey = dummy_journey_factory(passenger_scenario, "agent_1")
        cs_node = passenger_scenario.network.node_by_creator["station_1"]
        journey._insert_station(
            StationSolutionNode(
                name=cs_node.name,
                type=NodeType.station,
                location=cs_node.location,
                cs_name="station_1",
            ),
            -1,
        )
        assert cs_node.name in journey.visited_stations
        # _remove_station keys by the specific visited node name (cs_node.name,
        # e.g., a duplicate-copy name like "f_1_1"), not the abstract physical
        # station id ("station_1") -- same distinction visited_stations makes.
        soc_feasible, removed = journey._remove_station(cs_node.name)
        assert removed is True
        assert soc_feasible is True
        assert cs_node.name not in journey.visited_stations

    def test_remove_station_not_visited_returns_removed_false(
        self, passenger_scenario, dummy_journey_factory
    ) -> None:
        journey = dummy_journey_factory(passenger_scenario, "agent_1")
        cs_node = passenger_scenario.network.node_by_creator["station_1"]
        soc_feasible, removed = journey._remove_station(cs_node.name)
        assert removed is False
        assert soc_feasible is True  # feasible by default: nothing changed

    def test_remove_request_reverts_state(
        self, passenger_scenario, dummy_journey_factory
    ) -> None:
        journey = dummy_journey_factory(passenger_scenario, "agent_1")
        r_nodes = passenger_scenario.network.node_by_creator["request_1"]
        p_node = next(n for n in r_nodes if n.type == NodeType.pickup)
        d_node = next(n for n in r_nodes if n.type == NodeType.delivery)
        journey._insert_request(
            RequestSolutionNode(
                name=p_node.name,
                type=NodeType.pickup,
                location=p_node.location,
                request_name="request_1",
            ),
            RequestSolutionNode(
                name=d_node.name,
                type=NodeType.delivery,
                location=d_node.location,
                request_name="request_1",
            ),
            -1,
            -1,
        )
        assert not journey.is_unused
        soc_feasible, removed = journey._remove_request("request_1")
        assert removed is True
        assert soc_feasible is True
        assert journey.is_unused
        assert "request_1" not in journey.assigned_requests

    def test_remove_request_not_assigned_returns_removed_false(
        self, passenger_scenario, dummy_journey_factory
    ) -> None:
        journey = dummy_journey_factory(passenger_scenario, "agent_1")
        soc_feasible, removed = journey._remove_request("request_1")
        assert removed is False
        assert soc_feasible is True  # feasible by default: nothing changed


class TestJourneyProperties:
    def test_is_unused_true_for_fresh_journey(
        self, passenger_scenario, dummy_journey_factory
    ) -> None:
        journey = dummy_journey_factory(passenger_scenario, "agent_1")
        assert journey.is_unused
        assert journey.is_valid

    def test_route_and_nodes_consistent_length(
        self, passenger_scenario, dummy_journey_factory
    ) -> None:
        journey = dummy_journey_factory(passenger_scenario, "agent_1")
        assert len(journey.route) == len(journey.nodes) == 2
