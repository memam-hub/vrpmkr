"""
Regression tests: a recipe gives the same scenario in every release and on every
operating system, unless the version of the scenario generator changes.
"""

import hashlib
import json

import pytest

from vrpmkr import (
    InstanceMaker,
    PassengerAgent,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
    TownStyle,
)
from vrpmkr.recipe import generator_versions

pytestmark = pytest.mark.regression

# If these scenarios change on purpose, add a version to GENERATOR_RELEASES and replace
# both the version and the checksums.
PINNED_VERSION = 7
PINNED_CHECKSUMS = {
    (
        ProblemContext.DARP,
        ScenarioSize.M,
        ScenarioType.RANDOM,
    ): "75e4a331c2cdb7276cc5e9cbc4da060928cc3c5ce515bc668f4a379f87b04291",
    (
        ProblemContext.VRPPD,
        ScenarioSize.M,
        ScenarioType.CLUSTERED,
    ): "722709ec2995f2b28a9251483d9e62debb15a69f7fbe063c09b3dd473050df32",
    (
        ProblemContext.VRPB,
        ScenarioSize.M,
        ScenarioType.MIXED,
    ): "a7f6c28070cc17fc3f88465b297b1399ec0dc07d8e205d3c1111c933306c3e1d",
    (
        ProblemContext.VRPL,
        ScenarioSize.M,
        ScenarioType.RANDOM,
    ): "b97e91864d00db3a55b6378eb73d756db59e899eef839dae2e933b183c3ef11d",
    (
        ProblemContext.VRPMDP,
        ScenarioSize.M,
        ScenarioType.CLUSTERED,
    ): "01a20b165f6c904cddd9db1c193ae4b321a50a30704c61e13a516204b95d0290",
    (
        ProblemContext.DARP,
        ScenarioSize.L,
        ScenarioType.MIXED,
    ): "55d9ceb525b7f961177de8cc8b0b402bb337e938be133b4c807e72d5ec9639d4",
    (
        ProblemContext.VRPL,
        ScenarioSize.L,
        ScenarioType.CLUSTERED,
    ): "09ac7f7adeb2e2f691edf61cf05263da012eab24537d0c44d088682651ba2130",
}
PINNED_STREET_CHECKSUM = (
    "9db882c1c5296789dd308e71764f51bdc8b3f5ca8abfe5a9161458c0546941c3"
)
# Same for the generated maps, see TownStyle.
PINNED_MAP_VERSION = 10
PINNED_MAP_CHECKSUMS = {
    "grid_city": "5bb2dbdc83faa0a9c4c318a9dcd1c5283290a3710d22a97fcfb6a2d0b4253a9c",
    "old_town": "213c3437b3ee620f1e056900b552f0557116767d3a2ae20bd4dcb1ec0a9ea2d9",
    "small_town": "48085024e23c5bf85f32fa71cff1a6b61fe01bbd5496b18d837f376dadd57012",
}


def _checksum(
    context: ProblemContext, size: ScenarioSize, spatial_type: ScenarioType
) -> str:
    instance = InstanceMaker(seed=42).generate_one(
        size,
        spatial_type,
        ScenarioArrival.OVERLAPPING,
        ScenarioTiming.TIGHT,
        context=context,
    )
    return instance.recipe().checksum


def test_checksums_are_pinned_for_the_current_version() -> None:
    current = generator_versions(has_generated_map=True)
    assert current == {"scenario": PINNED_VERSION, "map": PINNED_MAP_VERSION}


@pytest.mark.parametrize("name", list(PINNED_MAP_CHECKSUMS))
def test_maps_change_only_with_the_generator_version(name) -> None:
    town = getattr(TownStyle, name)().make_map(seed=42)
    content = json.dumps(town.to_dict()).encode()
    assert hashlib.sha256(content).hexdigest() == PINNED_MAP_CHECKSUMS[name]


@pytest.mark.parametrize("key", list(PINNED_CHECKSUMS))
def test_scenarios_change_only_with_the_generator_version(key) -> None:
    assert _checksum(*key) == PINNED_CHECKSUMS[key]


def test_routes_on_a_street_map_change_only_with_the_generator_version(town) -> None:
    slow = PassengerAgent(location=(0.0, 0.0), node_idx=0, max_speed_km_h=60.0)
    instance = InstanceMaker(seed=42).generate_one(
        ScenarioSize.M,
        ScenarioType.RANDOM,
        ScenarioArrival.OVERLAPPING,
        ScenarioTiming.TIGHT,
        context=ProblemContext.DARP,
        agent_pool=[(slow, "depot_1")],
        streets=town,
    )
    assert instance.recipe().checksum == PINNED_STREET_CHECKSUM
