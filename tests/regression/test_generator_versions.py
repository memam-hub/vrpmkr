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
PINNED_VERSION = 10
PINNED_CHECKSUMS = {
    (
        ProblemContext.DARP,
        ScenarioSize.M,
        ScenarioType.RANDOM,
    ): "d14626618453a7b0205357ed7e3f4c941a382e34f71aac13e41487866efec5f9",
    (
        ProblemContext.VRPPD,
        ScenarioSize.M,
        ScenarioType.CLUSTERED,
    ): "abd2aa2881e3fec614fe270c03853964956610828aeb3c420f71b29b7eb78272",
    (
        ProblemContext.VRPB,
        ScenarioSize.M,
        ScenarioType.MIXED,
    ): "46d71062f33f609ea0097c0d811867aa10ba4f67ff1164d3c88f51dd79dfaf55",
    (
        ProblemContext.VRPL,
        ScenarioSize.M,
        ScenarioType.RANDOM,
    ): "18b446fa89e598427a9811768d3c57452dbaa4b9ccd28292abbb3b703d398b3c",
    (
        ProblemContext.VRPMDP,
        ScenarioSize.M,
        ScenarioType.CLUSTERED,
    ): "ccb564d794e0a33feb441643fc31da8a1f1b795376bcb2499cf8f90d53bf2c44",
    (
        ProblemContext.DARP,
        ScenarioSize.L,
        ScenarioType.MIXED,
    ): "8ea290ce7b70e2e011c28417fc0200b2b9ba06fbee747a17ca51f7fb772d1195",
    (
        ProblemContext.VRPL,
        ScenarioSize.L,
        ScenarioType.CLUSTERED,
    ): "b3c6b365ca91a5e6a9818a9b7ac22d27de65a3f059d935a31d6cbfe48ed31126",
}
PINNED_STREET_CHECKSUM = (
    "f55174df7b637badf7c9c44172f3aef976b97247e5c987de8ddee4deee168e7f"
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
