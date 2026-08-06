"""Unit tests for LoadCapacityModel, ChargingStation, and DepotNode."""

import pytest

from evrpgen import ChargingStation, DepotNode, LoadCapacityModel

pytestmark = pytest.mark.unit


class TestLoadCapacityModel:
    def test_defaults(self) -> None:
        m = LoadCapacityModel()
        assert m.min_load == 0.0
        assert m.max_load == 8.0

    @pytest.mark.parametrize(
        "load,expected",
        [
            (0.0, True),
            (8.0, True),
            (4.0, True),
            (8.0001, False),
            (-0.0001, False),
        ],
    )
    def test_can_carry_boundaries(self, load, expected) -> None:
        m = LoadCapacityModel(min_load=0.0, max_load=8.0)
        assert m.can_carry(load) is expected

    def test_min_greater_than_max_raises(self) -> None:
        with pytest.raises(ValueError):
            LoadCapacityModel(min_load=10.0, max_load=5.0)

    def test_negative_min_load_raises(self) -> None:
        with pytest.raises(ValueError):
            LoadCapacityModel(min_load=-1.0, max_load=5.0)

    def test_to_dict_from_dict_round_trip(self) -> None:
        m = LoadCapacityModel(min_load=1.0, max_load=500.0)
        m2 = LoadCapacityModel.from_dict(m.to_dict())
        assert m2.min_load == m.min_load
        assert m2.max_load == m.max_load


class TestChargingStation:
    def test_valid_construction(self) -> None:
        cs = ChargingStation(location=(1.0, 2.0), node_idx=0)
        assert cs.location == (1.0, 2.0)

    def test_to_dict_from_dict_round_trip(self) -> None:
        cs = ChargingStation(location=(1.0, 2.0), node_idx=3)
        cs2 = ChargingStation.from_dict(cs.to_dict())
        assert cs2.location == cs.location
        assert cs2.node_idx == cs.node_idx


class TestDepotNode:
    def test_valid_construction(self) -> None:
        d = DepotNode(location=(0.0, 0.0), node_idx=0)
        assert d.location == (0.0, 0.0)

    def test_to_dict_from_dict_round_trip(self) -> None:
        d = DepotNode(location=(3.0, 4.0), node_idx=1)
        d2 = DepotNode.from_dict(d.to_dict())
        assert d2.location == d.location
        assert d2.node_idx == d.node_idx
