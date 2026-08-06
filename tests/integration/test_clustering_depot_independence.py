"""
Integration test: depot/charging-station placement is independent of the
request spatial family (ScenarioType) -- sample_depots/sample_stations never
consult cluster state, unlike request-location sampling.
"""

import pytest

from evrpgen import ChargingStation, InstanceMaker
from evrpgen.generator import ScenarioType

pytestmark = pytest.mark.integration


def test_depot_and_station_placement_unaffected_by_cluster_state() -> None:
    """
    Set cluster state directly (no RNG consumption, unlike actually
    calling _setup_clusters) and confirm sample_depots/sample_stations
    produce byte-identical output to a baseline maker with no cluster state
    at all -- the real, structural guarantee behind "cluster-agnostic
    placement", not just a statistical approximation of it.
    """
    baseline = InstanceMaker(seed=11)
    baseline_depots = baseline.sample_depots(3)
    baseline_stations = baseline.sample_stations(4)

    clustered = InstanceMaker(seed=11)
    clustered._type = ScenarioType.CLUSTERED
    clustered._mix_ratio = 1.0
    clustered._clusters = [
        {"center": (12_000.0, 12_000.0), "sigma_m": 300.0, "weight": 0.6},
        {"center": (18_000.0, 18_000.0), "sigma_m": 500.0, "weight": 0.4},
    ]
    clustered_depots = clustered.sample_depots(3)
    clustered_stations = clustered.sample_stations(4)

    assert {k: v.location for k, v in baseline_depots.items()} == {
        k: v.location for k, v in clustered_depots.items()
    }
    assert {k: v.location for k, v in baseline_stations.items()} == {
        k: v.location for k, v in clustered_stations.items()
    }


def test_depot_and_station_placement_unaffected_by_mixed_state() -> None:
    baseline = InstanceMaker(seed=23)
    baseline_depots = baseline.sample_depots(2)
    baseline_stations = baseline.sample_stations(3)

    mixed = InstanceMaker(seed=23)
    mixed._type = ScenarioType.MIXED
    mixed._mix_ratio = 0.45
    mixed._clusters = [
        {"center": (14_000.0, 14_000.0), "sigma_m": 400.0, "weight": 1.0},
    ]
    mixed_depots = mixed.sample_depots(2)
    mixed_stations = mixed.sample_stations(3)

    assert {k: v.location for k, v in baseline_depots.items()} == {
        k: v.location for k, v in mixed_depots.items()
    }
    assert {k: v.location for k, v in baseline_stations.items()} == {
        k: v.location for k, v in mixed_stations.items()
    }


def test_station_pool_kind_choice_also_unaffected_by_cluster_state() -> None:
    """Same guarantee, with a custom station_pool -- confirms it's not just
    the (x, y) location that's cluster-independent, but the whole method."""
    pool = [
        ChargingStation(location=(0.0, 0.0), node_idx=0, kind="fast"),
        ChargingStation(location=(0.0, 0.0), node_idx=0, kind="slow"),
    ]
    baseline = InstanceMaker(seed=31)
    baseline_stations = baseline.sample_stations(5, station_pool=pool)

    clustered = InstanceMaker(seed=31)
    clustered._type = ScenarioType.CLUSTERED
    clustered._clusters = [
        {"center": (16_000.0, 16_000.0), "sigma_m": 300.0, "weight": 1.0}
    ]
    clustered_stations = clustered.sample_stations(5, station_pool=pool)

    assert {k: (v.location, v.kind) for k, v in baseline_stations.items()} == {
        k: (v.location, v.kind) for k, v in clustered_stations.items()
    }
