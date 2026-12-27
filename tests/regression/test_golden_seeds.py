"""
Regression tests: recorded results of fixed seeds.

If a value changes without an intended change of the generator or the heuristic, that is
a bug. After an intended change, update the values and explain why in CHANGELOG.md.
"""

import json

import pytest
from conftest import generate

from vrpmkr import InstanceMaker, ProblemContext, ScenarioSize, ScenarioType

pytestmark = pytest.mark.regression

DARP, VRPB = ProblemContext.DARP, ProblemContext.VRPB
RANDOM = ScenarioType.RANDOM
NO_STATIONS = {"max_agents": 3, "requests": 4, "stations": 0, "duplicates": 0}

# size XS and seed 42: (context, type) -> (agents, requests, objective)
GOLDEN = {
    (DARP, RANDOM): (1, 5, 97.98405156549512),
    (VRPB, RANDOM): (1, 5, 92.75285495329966),
    (ProblemContext.VRPL, RANDOM): (1, 5, 92.75285495329966),
    (ProblemContext.VRPMDP, RANDOM): (1, 5, 97.78660535435927),
    (ProblemContext.VRPPD, RANDOM): (1, 5, 94.81817238814577),
    (DARP, ScenarioType.CLUSTERED): (1, 5, 96.90357568649144),
    (VRPB, ScenarioType.CLUSTERED): (1, 5, 72.14338713779038),
    (DARP, ScenarioType.MIXED): (1, 5, 98.06320845346292),
    (VRPB, ScenarioType.MIXED): (1, 5, 76.74803742081308),
}


def _summary(instance) -> tuple[int, int, float]:
    data = instance.scenario.generation_data
    objective = instance.solution.solution_info.objective
    return data["nr_agents"], data["nr_requests"], objective


@pytest.mark.parametrize(("context", "spatial_type"), list(GOLDEN))
def test_seed_gives_the_recorded_result(context, spatial_type) -> None:
    instance = generate(
        InstanceMaker(seed=42), ScenarioSize.XS, context, spatial_type=spatial_type
    )
    assert _summary(instance) == pytest.approx(GOLDEN[context, spatial_type])


def test_seed_without_stations_gives_the_recorded_result() -> None:
    instance = generate(
        InstanceMaker(seed=42), ScenarioSize.CUSTOM, DARP, custom_counts=NO_STATIONS
    )
    assert _summary(instance) == pytest.approx((1, 4, 90.30295502914346))


def test_fresh_instance_makers_reproduce_identical_output() -> None:
    first, second = (
        generate(
            InstanceMaker(seed=99),
            context=ProblemContext.VRPMDP,
            spatial_type=ScenarioType.CLUSTERED,
        )
        for _ in range(2)
    )
    assert json.dumps(first.scenario.to_dict()) == json.dumps(second.scenario.to_dict())
    solutions = [i.solution.to_dict() for i in (first, second)]
    assert solutions[0] == solutions[1]
