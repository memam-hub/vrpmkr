"""Integration test: clusters only affect requests, not depots and stations."""

import pytest
from conftest import ORIGIN

from vrpmkr import ChargingStation, InstanceMaker, ScenarioType

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("kinds", [None, ["fast", "slow"]])
def test_depots_and_stations_do_not_depend_on_clusters(kinds) -> None:
    pool = kinds and [ChargingStation(**ORIGIN, kind=kind) for kind in kinds]
    found = []
    for clusters in (None, [((12_000.0, 12_000.0), 0.6), ((18_000.0, 18_000.0), 0.4)]):
        maker = InstanceMaker(seed=11)
        if clusters:
            # set directly: _setup_clusters would draw random numbers
            maker._type = ScenarioType.CLUSTERED
            maker._clusters = [
                {"center": center, "sigma_m": 300.0, "weight": weight}
                for center, weight in clusters
            ]
        depots = maker.sample_depots(3)
        stations = maker.sample_stations(5, station_pool=pool)
        found.append(
            [d.location for d in depots.values()]
            + [(s.location, s.kind) for s in stations.values()]
        )
    assert found[0] == found[1]
