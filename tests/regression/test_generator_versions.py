"""
Regression tests: a recipe gives the same scenario in every release and on every
operating system, unless the version of the scenario generator changes.
"""

import pytest

from vrpmkr import (
    InstanceMaker,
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
PINNED_VERSION = 1
PINNED_CHECKSUMS = {
    (
        ProblemContext.DARP,
        ScenarioSize.M,
        ScenarioType.RANDOM,
    ): "f8bfe30084003e21dcb2e9f43b0a450a683278f3701169a0fd23d8a48bbb3913",
    (
        ProblemContext.VRPPD,
        ScenarioSize.M,
        ScenarioType.CLUSTERED,
    ): "7bb8058bc7a28b694d0a7f7b289fdc7b075bb5fb55d36803c956d14e6cc2614c",
    (
        ProblemContext.VRPB,
        ScenarioSize.M,
        ScenarioType.MIXED,
    ): "9b2dd2ce1ffdc33f99c03fe8a2c1d3b5d1e2a40acaa33303bfabfc5e388e58a6",
    (
        ProblemContext.VRPL,
        ScenarioSize.M,
        ScenarioType.RANDOM,
    ): "9d0760eb51228a9676279b0f41e5c41ea7edbeaf98eda8415ba93b9c17c90780",
    (
        ProblemContext.VRPMDP,
        ScenarioSize.M,
        ScenarioType.CLUSTERED,
    ): "6a43fa30b2838b162c47406ae92d08002971632e5c1c52010b0f54c80a6159f0",
    (
        ProblemContext.DARP,
        ScenarioSize.L,
        ScenarioType.MIXED,
    ): "2dc914b82b72e95c90b265dc0031312b0023f4f68b4cada0cc0a4cfc1dc6a9a0",
    (
        ProblemContext.VRPL,
        ScenarioSize.L,
        ScenarioType.CLUSTERED,
    ): "9252435e5c042fab146954f22d7094d5562ac3bf5c2e99ba6be20febd14223a9",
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
    assert generator_versions()["scenario"] == PINNED_VERSION


@pytest.mark.parametrize("key", list(PINNED_CHECKSUMS))
def test_scenarios_change_only_with_the_generator_version(key) -> None:
    assert _checksum(*key) == PINNED_CHECKSUMS[key]
