"""Integration tests: which driving cycle, top speed, and traffic level applies."""

import itertools
import json

import pytest

from vrpmkr import (
    DrivingCycle,
    DrivingProfile,
    FreightAgent,
    InstanceMaker,
    ProblemContext,
    ProblemInstance,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
    TrafficLevel,
)

pytestmark = pytest.mark.integration

HERE = {"location": (0.0, 0.0), "node_idx": 0}


def _generate(context: ProblemContext = ProblemContext.VRPB, **kwargs):
    return InstanceMaker(seed=3).generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        context=context,
        **kwargs,
    )


def _assert_agents_drive_like(
    instance: ProblemInstance, profiles: list[DrivingProfile]
) -> None:
    """Compare the trips of the agents, in their order, with the given profiles."""
    network = instance.scenario.network
    names = [n.name for n in network.nodes]
    for a_name, profile in zip(instance.scenario.agents, profiles, strict=False):
        for n1, n2 in itertools.pairwise(names):
            time = sum(t for _, t in profile.segments(network.dist(n1, n2)))
            assert network.time(n1, n2, a_name) == pytest.approx(time)


@pytest.mark.parametrize("context", [ProblemContext.DARP, ProblemContext.VRPB])
def test_wltc_is_the_default(context) -> None:
    _assert_agents_drive_like(_generate(context), [DrivingProfile(DrivingCycle.wltc())])


def test_own_cycle_and_top_speed_of_an_agent_apply() -> None:
    cycle = DrivingCycle.constant(8.0)
    own = DrivingCycle.constant(6.0)
    instance = _generate(
        driving_cycle=cycle,
        agent_pool=[
            (FreightAgent(**HERE), "depot_1"),
            (FreightAgent(**HERE, driving_cycle=own), "depot_1"),
            (FreightAgent(**HERE, max_speed_km_h=18.0), "depot_1"),
        ],
    )
    profiles = [
        DrivingProfile(cycle),
        DrivingProfile(own),
        DrivingProfile(cycle, 18.0),
    ]
    _assert_agents_drive_like(instance, profiles)


def test_light_traffic_is_faster_and_is_saved(tmp_path) -> None:
    dense, light = _generate(), _generate(traffic=TrafficLevel.LIGHT)
    profile = DrivingProfile(DrivingCycle.wltc(), 80.0, TrafficLevel.LIGHT)
    _assert_agents_drive_like(light, [profile])
    nodes = [n.name for n in light.scenario.network.nodes[-2:]]
    assert light.scenario.network.time(*nodes) < dense.scenario.network.time(*nodes)
    loaded = ProblemInstance.from_json(light.to_json(tmp_path / "a.json"))
    assert json.dumps(loaded.to_dict()) == json.dumps(light.to_dict())
    again = InstanceMaker.from_recipe(light.recipe())
    assert json.dumps(again.to_dict()) == json.dumps(light.to_dict())
