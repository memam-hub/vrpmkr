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
PINNED_VERSION = 9
PINNED_CHECKSUMS = {
    (
        ProblemContext.DARP,
        ScenarioSize.M,
        ScenarioType.RANDOM,
    ): "5765522b694e32bde4461d43403dbeb6ffcd550a9111ec4d63187d98910294c2",
    (
        ProblemContext.VRPPD,
        ScenarioSize.M,
        ScenarioType.CLUSTERED,
    ): "b2a23cb5d68d2eca9978dcf2eaa5f6fc2e5e0dc058237318b538bbf4d2e42183",
    (
        ProblemContext.VRPB,
        ScenarioSize.M,
        ScenarioType.MIXED,
    ): "63c86adc61a2d22ba42f6e4482d8e520b99ef3fedfe9c1594a5727a7bad444fa",
    (
        ProblemContext.VRPL,
        ScenarioSize.M,
        ScenarioType.RANDOM,
    ): "0dc2b4dea0cc09d6f0466141977511ecf4e5efadea220458fb7b4c27b7201bd5",
    (
        ProblemContext.VRPMDP,
        ScenarioSize.M,
        ScenarioType.CLUSTERED,
    ): "c47e84c8ff0c2e37633dacb98b8891bb08a5898e70654ef44267a46d41a6203a",
    (
        ProblemContext.DARP,
        ScenarioSize.L,
        ScenarioType.MIXED,
    ): "c84d2d4347936e9edaa2829b9bca88fd6e361b712e2fa8f54eb8b202e3d0974e",
    (
        ProblemContext.VRPL,
        ScenarioSize.L,
        ScenarioType.CLUSTERED,
    ): "f161b8bf0b693db354e258ea916333c00821f54c80ed6cb51c389da6d1a0a804",
}
PINNED_STREET_CHECKSUM = (
    "b08a4fb67994649b66d7dad9d38f982ff8357208a82b555778cc6937d31f486b"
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
