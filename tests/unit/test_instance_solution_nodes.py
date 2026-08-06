"""Unit tests for solution node classes (BaseSolutionNode dispatch, round trip)."""

import pytest

from evrpgen import (
    BaseSolutionNode,
    FinalSolutionNode,
    InitialSolutionNode,
    RequestSolutionNode,
    StationSolutionNode,
)
from evrpgen.network import NodeType

pytestmark = pytest.mark.unit


ALL_NODE_TYPES_AND_EXPECTED_CLASS = [
    (NodeType.initial, InitialSolutionNode),
    (NodeType.pickup, RequestSolutionNode),
    (NodeType.delivery, RequestSolutionNode),
    (NodeType.freight, RequestSolutionNode),
    (NodeType.station, StationSolutionNode),
    (NodeType.final, FinalSolutionNode),
]


class TestSolutionNodeDispatch:
    @pytest.mark.parametrize(
        "node_type,expected_cls", ALL_NODE_TYPES_AND_EXPECTED_CLASS
    )
    def test_from_dict_dispatches_to_expected_class(
        self, node_type, expected_cls
    ) -> None:
        data = {
            "name": "x_1",
            "type": node_type,
            "location": (0.0, 0.0),
        }
        node = BaseSolutionNode.from_dict(data)
        assert isinstance(node, expected_cls)

    def test_round_trip_preserves_fields(self) -> None:
        node = RequestSolutionNode(
            name="p_1",
            type=NodeType.pickup,
            location=(1.0, 2.0),
            t_arr=5.0,
            t_dep=6.0,
            load_arr=1.0,
            load_dep=2.0,
            soc_arr=0.9,
            soc_dep=0.9,
            request_name="request_1",
            t_wtg=1.0,
            t_dly=0.0,
        )
        node2 = BaseSolutionNode.from_dict(node.to_dict())
        assert node2 == node

    def test_freight_node_uses_request_solution_node_fields(self) -> None:
        node = RequestSolutionNode(
            name="s_1",
            type=NodeType.freight,
            location=(0.0, 0.0),
            request_name="request_1",
        )
        data = node.to_dict()
        node2 = BaseSolutionNode.from_dict(data)
        assert isinstance(node2, RequestSolutionNode)
        assert node2.request_name == "request_1"
