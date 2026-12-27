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
PINNED_VERSION = 12
PINNED_CHECKSUMS = {
    (
        ProblemContext.DARP,
        ScenarioSize.M,
        ScenarioType.RANDOM,
    ): "7726daafaf15a9d2026a8a6943260264564142a9f2d9057fa6fd5f194fab3d36",
    (
        ProblemContext.VRPPD,
        ScenarioSize.M,
        ScenarioType.CLUSTERED,
    ): "8163cb6f25bd304a529f660170ce6316ed1bf51743a63485c2258e638ead27bc",
    (
        ProblemContext.VRPB,
        ScenarioSize.M,
        ScenarioType.MIXED,
    ): "e718fd5abf6e2f8071083bc675950ea9b3de8665b550dd37cd615f69c2ef4017",
    (
        ProblemContext.VRPL,
        ScenarioSize.M,
        ScenarioType.RANDOM,
    ): "ee977cc78c7e73744cd645f0d8efbd0c377dffea4dfe342768330434fbd34183",
    (
        ProblemContext.VRPMDP,
        ScenarioSize.M,
        ScenarioType.CLUSTERED,
    ): "ef7f000f9a65e6089ccccefbc2ffcf0c26b07b033c59ea6dfc09c1e5351dfdc2",
    (
        ProblemContext.DARP,
        ScenarioSize.L,
        ScenarioType.MIXED,
    ): "00da567d4b691f303013ce82b3a120df08a38b246bef97eea63033fee1edd7f5",
    (
        ProblemContext.VRPL,
        ScenarioSize.L,
        ScenarioType.CLUSTERED,
    ): "83d7ea9c7f9d200a3491d35649e087ec168a4095210a80f54cec2ca90d791176",
}
PINNED_STREET_CHECKSUM = (
    "f55174df7b637badf7c9c44172f3aef976b97247e5c987de8ddee4deee168e7f"
)
# Same for the generated maps, see TownStyle.
PINNED_MAP_VERSION = 11
PINNED_MAP_CHECKSUMS = {
    "grid_city": "8947282d4d46318a31ede4d240944ae914e081b16985dc51943727fadd40d4c3",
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
