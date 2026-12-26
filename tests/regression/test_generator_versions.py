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
PINNED_VERSION = 5
PINNED_CHECKSUMS = {
    (
        ProblemContext.DARP,
        ScenarioSize.M,
        ScenarioType.RANDOM,
    ): "a880856801f2e981df85aa0252d7669f87e63ad47a5d58be25dcb1cb0132006d",
    (
        ProblemContext.VRPPD,
        ScenarioSize.M,
        ScenarioType.CLUSTERED,
    ): "4a6417d130d9eeb911453fe43b70881cb32deef438f7034827d8362835af4072",
    (
        ProblemContext.VRPB,
        ScenarioSize.M,
        ScenarioType.MIXED,
    ): "ab0067eb8338cb42af5eb50683c4b8e8b4d6af5a3990996c4f50c1943e70ffe4",
    (
        ProblemContext.VRPL,
        ScenarioSize.M,
        ScenarioType.RANDOM,
    ): "42dbef0ec6b323e280c9d17b6d7edfffe078286630e49e8b2aa4d2f45fd6bcb1",
    (
        ProblemContext.VRPMDP,
        ScenarioSize.M,
        ScenarioType.CLUSTERED,
    ): "0b49f542f1554f6a5fe8ac6b3a50f2badde6e0fa95e4ef50968871cb7d82fce1",
    (
        ProblemContext.DARP,
        ScenarioSize.L,
        ScenarioType.MIXED,
    ): "335557587541e55f4d18bf5404d71c7558a9c786b719a1a45dae771ee9420bc2",
    (
        ProblemContext.VRPL,
        ScenarioSize.L,
        ScenarioType.CLUSTERED,
    ): "7d9e9ee01658ec655253e04ea429b8b9aba9f3081c0f22e3a8ef73287cf9c028",
}
PINNED_STREET_CHECKSUM = (
    "46f3055f34ea292ec65e2bad5fbbd607071ac9e212762d76e776d8ded29dfc12"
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
