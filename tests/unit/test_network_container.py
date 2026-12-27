"""Unit tests for the nodes and trips of a Network."""

import math

import numpy as np
import pytest
from conftest import ORIGIN, make_scenario

from vrpmkr import (
    BaseAgent,
    ChargingStation,
    DrivingCycle,
    FreightAgent,
    FreightRequest,
    Network,
    NodeType,
    ProblemContext,
)
from vrpmkr.network import NodeName

pytestmark = pytest.mark.unit


def _network(agents: list[BaseAgent], cycle: DrivingCycle | None = None) -> Network:
    """One stop at 5 km from the depot, and one station."""
    stop = FreightRequest(location=(3_000.0, 4_000.0), node_idx=0, load_pickup=10.0)
    station = ChargingStation(location=(500.0, 500.0), node_idx=0)
    return make_scenario(
        ProblemContext.VRPB, agents, [stop], [station], driving_cycle=cycle
    ).network


class TestNames:
    @pytest.mark.parametrize(
        ("make", "prefix"),
        [
            (NodeName.make_initial_name, "a"),
            (NodeName.make_pickup_name, "p"),
            (NodeName.make_delivery_name, "d"),
            (NodeName.make_freight_name, "s"),
            (NodeName.make_final_name, "h"),
        ],
    )
    def test_name_consists_of_prefix_and_index(self, make, prefix) -> None:
        assert make(42) == f"{prefix}_42"
        assert NodeName.index(make(42)) == 42

    def test_ride_has_two_names(self) -> None:
        assert NodeName.make_request_names(7) == ("p_7", "d_7")


class TestNodes:
    def test_ride_has_two_nodes_in_order(self, passenger_scenario) -> None:
        network = passenger_scenario.network
        pickup, delivery = network.pickup_delivery_nodes("request_1")
        assert (pickup.type, delivery.type) == (NodeType.pickup, NodeType.delivery)
        request = passenger_scenario.passenger_request("request_1")
        assert request.pickup_node_idx == pickup.index
        assert request.delivery_node_idx == delivery.index

    def test_others_have_one_node(self, freight_scenario) -> None:
        network = freight_scenario.network
        assert network.single_node("depot_1").type == NodeType.final
        assert network.single_node("agent_1").type == NodeType.initial
        stop = network.single_node("request_1")
        assert stop.type == NodeType.freight
        assert freight_scenario.freight_request("request_1").node_idx == stop.index

    def test_lookups_check_the_kind(self, passenger_scenario, freight_scenario) -> None:
        for lookup in (
            passenger_scenario.network.single_node,
            passenger_scenario.freight_request,
            freight_scenario.network.pickup_delivery_nodes,
            freight_scenario.passenger_request,
        ):
            with pytest.raises(TypeError):
                lookup("request_1")


class TestTrips:
    def test_distance_and_time_match_a_calculation_by_hand(self) -> None:
        cycle = DrivingCycle.constant(10.0)
        network = _network([FreightAgent(**ORIGIN)], cycle)
        assert network.dist("a_1", "s_1") == pytest.approx(math.hypot(3_000, 4_000))
        assert network.time("a_1", "s_1") == pytest.approx(5_000.0 / 10.0 / 60.0)

    def test_dict_round_trip(self) -> None:
        network = _network([FreightAgent(**ORIGIN)])
        loaded = Network.from_dict(network.to_dict())
        for trip in (("a_1", "s_1"), ("s_1", "h_1")):
            assert loaded.dist(*trip) == pytest.approx(network.dist(*trip))
            assert loaded.time(*trip) == pytest.approx(network.time(*trip))

    def test_given_distances_and_times_are_used_and_saved(self) -> None:
        nodes = _network([FreightAgent(**ORIGIN)]).nodes
        distances = np.full((len(nodes),) * 2, 6_000.0)
        network = Network(nodes, distances_m=distances, times_min=distances / 600.0)
        for table in (network, Network.from_dict(network.to_dict())):
            assert table.dist("a_1", "s_1") == pytest.approx(6_000.0)
            assert table.time("a_1", "s_1") == pytest.approx(10.0)
            # a constant 10 m/s
            assert table.segments("a_1", "s_1") == [pytest.approx((10.0, 10.0))]

    @pytest.mark.parametrize("shape", [(2, 2), (4, 3), (4,)])
    def test_tables_need_a_row_and_a_column_per_node(self, shape) -> None:
        nodes = _network([FreightAgent(**ORIGIN)]).nodes
        with pytest.raises(ValueError, match="matri"):
            Network(nodes, distances_m=np.zeros(shape))

    def test_agent_uses_its_own_cycle_if_it_has_one(self) -> None:
        agents = [
            FreightAgent(**ORIGIN),
            FreightAgent(**ORIGIN, driving_cycle=DrivingCycle.constant(20.0)),
        ]
        network = _network(agents, DrivingCycle.constant(5.0))
        nominal = network.time("a_1", "s_1")
        assert network.time("a_1", "s_1", "agent_1") == pytest.approx(nominal)
        assert network.time("a_1", "s_1", "agent_2") == pytest.approx(nominal / 4.0)


class TestAgentsShareTheirTrips:
    """Agents that drive alike use one table, whatever object their cycle is."""

    @pytest.mark.parametrize(
        ("own", "nominal"),
        [
            ([None] * 20, DrivingCycle.wltc()),
            ([None, DrivingCycle.wltc()], DrivingCycle.wltc()),
            ([DrivingCycle.constant(15.0)] * 2, DrivingCycle.wltc()),
        ],
        ids=["no own cycle", "same as nominal", "same own cycle"],
    )
    def test_equal_cycles_share_one_table(self, own, nominal) -> None:
        cycles = [c and DrivingCycle.from_dict(c.to_dict()) for c in own]
        agents = [FreightAgent(**ORIGIN, driving_cycle=cycle) for cycle in cycles]
        network = _network(agents, nominal)
        by_name = {f"agent_{i}": a for i, a in enumerate(agents, start=1)}
        assert network.agents_by_trips(by_name) == [list(by_name)]
