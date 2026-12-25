"""
Regression tests: a recipe gives the same scenario in every release and on every
operating system, unless the version of the scenario generator changes.
"""

import pytest

from vrpmkr import (
    InstanceMaker,
    PassengerAgent,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
)
from vrpmkr.recipe import generator_versions

pytestmark = pytest.mark.regression

# If these scenarios change on purpose, add a version to GENERATOR_RELEASES and replace
# both the version and the checksums.
PINNED_VERSION = 2
PINNED_CHECKSUMS = {
    (
        ProblemContext.DARP,
        ScenarioSize.M,
        ScenarioType.RANDOM,
    ): "92235b51d16e1d0e3169b6f7a8f8af47dd37df173b3d0ff30a024a95449ccfbf",
    (
        ProblemContext.VRPPD,
        ScenarioSize.M,
        ScenarioType.CLUSTERED,
    ): "09a09bafc1c4c7b7a99c5750d1a2c36f33af6f297dee21e444e0b5b4c69f713c",
    (
        ProblemContext.VRPB,
        ScenarioSize.M,
        ScenarioType.MIXED,
    ): "2971a566181c8f799db5e17c6517cf0dd585ceb4757212cd7f3c860b74650205",
    (
        ProblemContext.VRPL,
        ScenarioSize.M,
        ScenarioType.RANDOM,
    ): "21a874af8ae28abdefb4d686572dcd66f9bedb6eebfe036e8b3a352a72a63043",
    (
        ProblemContext.VRPMDP,
        ScenarioSize.M,
        ScenarioType.CLUSTERED,
    ): "5fba8d129d19fc54ce2a38a135335c6cf548acff108ea2f0ed5be785332d92fc",
    (
        ProblemContext.DARP,
        ScenarioSize.L,
        ScenarioType.MIXED,
    ): "8b2f3782d6502a12e8f0ef165c7500f5071121ee7f9e74b3ab34009b9c4308e5",
    (
        ProblemContext.VRPL,
        ScenarioSize.L,
        ScenarioType.CLUSTERED,
    ): "54bc1dbe2b9d3cd7d08bc51cad78bb77d9561f561fac909e0927e3006f9ea0a3",
}
PINNED_STREET_CHECKSUM = (
    "5527622e7b769f2a57d0b7c3db19b317b55e918b5df67cb9866936ca43754b7b"
)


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
    assert generator_versions()["scenario"] == PINNED_VERSION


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
