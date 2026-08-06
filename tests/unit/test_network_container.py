"""Unit tests for evrpgen.network.NodeName and Network."""

import math

import pytest

from evrpgen import (
    ChargingStation,
    DepotNode,
    FreightAgent,
    FreightRequest,
    PassengerAgent,
    PassengerRequest,
)
from evrpgen.network import DrivingCycle, Network, NodeName, NodeType

pytestmark = pytest.mark.unit


class TestNodeName:
    @pytest.mark.parametrize(
        "maker,prefix",
        [
            (NodeName.make_initial_name, "a"),
            (NodeName.make_pickup_name, "p"),
            (NodeName.make_delivery_name, "d"),
            (NodeName.make_freight_name, "s"),
            (NodeName.make_final_name, "h"),
        ],
    )
    def test_name_prefix_and_index_round_trip(self, maker, prefix) -> None:
        for idx in [1, 2, 42]:
            name = maker(idx)
            assert name == f"{prefix}_{idx}"
            assert NodeName.index(name) == idx

    def test_make_request_names_returns_pickup_and_delivery(self) -> None:
        p_name, d_name = NodeName.make_request_names(7)
        assert p_name == "p_7"
        assert d_name == "d_7"


class TestNetworkFromData:
    def _build(self) -> tuple[dict[str, DepotNode], dict[str, ChargingStation]]:
        depots = {"depot_1": DepotNode(location=(0.0, 0.0), node_idx=0)}
        stations = {"station_1": ChargingStation(location=(5.0, 5.0), node_idx=0)}
        return depots, stations

    def test_passenger_requests_produce_two_nodes_each(self) -> None:
        agents = {
            "agent_1": PassengerAgent(
                location=(0.0, 0.0), node_idx=0, depot_name="depot_1"
            )
        }
        requests = {
            "request_1": PassengerRequest(
                pickup_location=(1.0, 1.0),
                delivery_location=(2.0, 2.0),
                pickup_node_idx=0,
                delivery_node_idx=0,
                load_psg=1,
            )
        }
        depots, stations = self._build()
        net = Network.from_data(
            agents,
            requests,
            stations,
            depots,
            nr_duplicates=0,
            driving_cycle=DrivingCycle.cadc_urban(),
        )
        r_nodes = net.node_by_creator["request_1"]
        assert isinstance(r_nodes, list)
        assert {n.type for n in r_nodes} == {NodeType.pickup, NodeType.delivery}
        assert (
            requests["request_1"].pickup_node_idx
            != requests["request_1"].delivery_node_idx
        )

    def test_freight_requests_produce_one_node_each(self) -> None:
        agents = {
            "agent_1": FreightAgent(
                location=(0.0, 0.0), node_idx=0, depot_name="depot_1"
            )
        }
        requests = {
            "request_1": FreightRequest(
                location=(1.0, 1.0),
                node_idx=0,
                load_pickup=10.0,
            )
        }
        depots, stations = self._build()
        net = Network.from_data(
            agents,
            requests,
            stations,
            depots,
            nr_duplicates=0,
            driving_cycle=DrivingCycle.cadc_freight(),
        )
        r_node = net.node_by_creator["request_1"]
        assert not isinstance(r_node, list)
        assert r_node.type == NodeType.freight
        assert requests["request_1"].node_idx == r_node.index

    def test_distance_and_time_match_direct_computation(self) -> None:
        agents = {
            "agent_1": FreightAgent(
                location=(0.0, 0.0), node_idx=0, depot_name="depot_1"
            )
        }
        requests = {
            "request_1": FreightRequest(
                location=(3000.0, 4000.0),
                node_idx=0,
                load_pickup=10.0,
            )
        }
        depots, stations = self._build()
        driving_cycle = DrivingCycle.constant(10.0)
        net = Network.from_data(
            agents,
            requests,
            stations,
            depots,
            nr_duplicates=0,
            driving_cycle=driving_cycle,
        )
        depot_node = net.node_by_creator["depot_1"]
        stop_node = net.node_by_creator["request_1"]
        expected_dist = math.dist(depot_node.location, stop_node.location)
        assert net.dist(depot_node.name, stop_node.name) == pytest.approx(expected_dist)
        expected_time = driving_cycle.time_from_dist(expected_dist)
        assert net.time(depot_node.name, stop_node.name) == pytest.approx(expected_time)

    def test_to_dict_from_dict_round_trip(self) -> None:
        agents = {
            "agent_1": FreightAgent(
                location=(0.0, 0.0), node_idx=0, depot_name="depot_1"
            )
        }
        requests = {
            "request_1": FreightRequest(
                location=(1.0, 1.0),
                node_idx=0,
                load_pickup=10.0,
            )
        }
        depots, stations = self._build()
        net = Network.from_data(
            agents,
            requests,
            stations,
            depots,
            nr_duplicates=0,
            driving_cycle=DrivingCycle.cadc_freight(),
        )
        net2 = Network.from_dict(net.to_dict())
        assert net2.dist("a_1", "s_1") == pytest.approx(net.dist("a_1", "s_1"))
        assert net2.time("a_1", "s_1") == pytest.approx(net.time("a_1", "s_1"))


class TestPerAgentDrivingCycleOverride:
    """The per-agent driving-cycle override mechanism: an agent whose own
    driving_cycle differs from the network's nominal one gets its own
    precomputed segments/times; agents with no override (or one identical
    to nominal) fall through to the shared nominal table; agents sharing an
    identical override cycle *value* share one precomputed table."""

    def _network(self, agents, driving_cycle=None) -> Network:
        depots = {"depot_1": DepotNode(location=(0.0, 0.0), node_idx=0)}
        requests = {
            "request_1": FreightRequest(
                location=(5_000.0, 0.0), node_idx=0, load_pickup=10.0
            )
        }
        stations = {}
        return Network.from_data(
            agents,
            requests,
            stations,
            depots,
            nr_duplicates=0,
            driving_cycle=driving_cycle or DrivingCycle.cadc_urban(),
        )

    def test_agent_with_no_override_uses_nominal(self) -> None:
        # PassengerAgent's driving_cycle genuinely stays None unless given
        # explicitly (unlike FreightAgent, which always defaults to
        # cadc_freight()) -- the right case to test "falls through to nominal".
        agent = PassengerAgent(location=(0.0, 0.0), node_idx=0, depot_name="depot_1")
        assert agent.driving_cycle is None
        net = self._network({"agent_1": agent})
        a_node, s_node = (
            net.node_by_creator["agent_1"],
            net.node_by_creator["request_1"],
        )
        assert net.time(a_node.name, s_node.name, "agent_1") == pytest.approx(
            net.time(a_node.name, s_node.name)
        )

    def test_agent_with_a_real_override_gets_different_time(self) -> None:
        fast_cycle = DrivingCycle.constant(30.0)
        agent = FreightAgent(
            location=(0.0, 0.0),
            node_idx=0,
            depot_name="depot_1",
            driving_cycle=fast_cycle,
        )
        net = self._network(
            {"agent_1": agent}, driving_cycle=DrivingCycle.constant(5.0)
        )
        a_node, s_node = (
            net.node_by_creator["agent_1"],
            net.node_by_creator["request_1"],
        )
        nominal_time = net.time(a_node.name, s_node.name)
        agent_time = net.time(a_node.name, s_node.name, "agent_1")
        assert agent_time < nominal_time  # faster cycle -> shorter time
        assert agent_time == pytest.approx(fast_cycle.time_from_dist(5_000.0))

    def test_agent_matching_nominal_value_is_not_treated_as_an_override(self) -> None:
        # a distinct DrivingCycle *instance*, but value-equal to nominal
        matching = DrivingCycle(anchors=DrivingCycle.cadc_urban().anchors)
        agent = FreightAgent(
            location=(0.0, 0.0),
            node_idx=0,
            depot_name="depot_1",
            driving_cycle=matching,
        )
        net = self._network({"agent_1": agent}, driving_cycle=DrivingCycle.cadc_urban())
        assert "agent_1" not in net._agent_cycle_sig
        assert not net._cycle_segments  # no redundant table built

    def test_agents_sharing_an_override_cycle_share_one_table(self) -> None:
        cycle = DrivingCycle.constant(15.0)
        agent_1 = FreightAgent(
            location=(0.0, 0.0), node_idx=0, depot_name="depot_1", driving_cycle=cycle
        )
        agent_2 = FreightAgent(
            location=(0.0, 0.0),
            node_idx=0,
            depot_name="depot_1",
            driving_cycle=DrivingCycle.constant(15.0),  # equal value, distinct object
        )
        net = self._network({"agent_1": agent_1, "agent_2": agent_2})
        assert len(net._cycle_segments) == 1  # deduplicated: one table, not two
        assert net._agent_cycle_sig["agent_1"] == net._agent_cycle_sig["agent_2"]

    def test_default_freight_agent_pool_shares_one_table_not_one_per_agent(
        self,
    ) -> None:
        # every default FreightAgent shares cadc_freight() -- confirms the
        # dedup actually protects the large-fleet case this was built for.
        agents = {
            f"agent_{i}": FreightAgent(
                location=(0.0, 0.0), node_idx=0, depot_name="depot_1"
            )
            for i in range(1, 21)
        }
        net = self._network(agents, driving_cycle=DrivingCycle.cadc_urban())
        assert len(net._cycle_segments) == 1
        assert len(net._agent_cycle_sig) == 20
