"""Integration tests: multi-depot dispatch and custom fleets (agent_pool)."""

import pytest

from evrpgen import (
    FreightAgent,
    LoadCapacityModel,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("nr_depots", [1, 2, 4])
def test_agents_dispatched_from_generated_depots(maker, nr_depots) -> None:
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=ProblemContext.VRPB,
        nr_depots=nr_depots,
    )
    assert len(instance.scenario.depots) == nr_depots
    for agent in instance.scenario.agents.values():
        assert agent.depot_name in instance.scenario.depots
        depot = instance.scenario.depots[agent.depot_name]
        assert agent.location == depot.location


def test_custom_agent_pool_dispatches_from_requested_depots(maker) -> None:
    van = FreightAgent(
        location=(0.0, 0.0),
        node_idx=0,
        load_model_in=LoadCapacityModel(min_load=0.0, max_load=400.0),
    )
    truck = FreightAgent(
        location=(0.0, 0.0),
        node_idx=0,
        load_model_in=LoadCapacityModel(min_load=0.0, max_load=2_000.0),
    )
    pool = [(van, "depot_1"), (truck, "depot_2")]
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=ProblemContext.VRPB,
        nr_depots=2,
        agent_pool=pool,
    )
    instance.solution.validate_solution_feasibility()
    for agent in instance.scenario.agents.values():
        if agent.depot_name == "depot_1":
            assert agent.load_model.max_load == 400.0
        else:
            assert agent.load_model.max_load == 2_000.0


def test_agent_pool_wrong_class_raises(maker) -> None:
    from evrpgen import PassengerAgent

    bad_pool = [(PassengerAgent(location=(0.0, 0.0), node_idx=0), "depot_1")]
    with pytest.raises(ValueError):
        maker.generate_one(
            ScenarioSize.S,
            ScenarioType.RANDOM,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            ScenarioStress.NORMAL,
            context=ProblemContext.VRPB,
            nr_depots=1,
            agent_pool=bad_pool,
        )


def test_agent_pool_unknown_depot_raises(maker) -> None:
    truck = FreightAgent(location=(0.0, 0.0), node_idx=0)
    bad_pool = [(truck, "depot_99")]
    with pytest.raises(ValueError):
        maker.generate_one(
            ScenarioSize.S,
            ScenarioType.RANDOM,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            ScenarioStress.NORMAL,
            context=ProblemContext.VRPB,
            nr_depots=1,
            agent_pool=bad_pool,
        )


class TestFleetGrowthCapacityPreCheck:
    """
    The cheap load-capacity pre-check in _try_build: a candidate fleet
    size that obviously cannot work (some request's peak load exceeds every
    agent's capacity in that specific probe) should be rejected without
    paying for a full Network/heuristic build -- and, most importantly,
    without changing the final generation outcome at all.
    """

    def test_doomed_small_probe_is_skipped_without_building_a_network(
        self, maker, monkeypatch
    ):
        from evrpgen.network import Network

        van = FreightAgent(
            location=(0.0, 0.0),
            node_idx=0,
            load_model_in=LoadCapacityModel(min_load=0.0, max_load=400.0),
        )
        truck = FreightAgent(
            location=(0.0, 0.0),
            node_idx=0,
            mass_no_load=7_000.0,
            battery_capacity_kWh=210.0,
            load_model_in=LoadCapacityModel(min_load=0.0, max_load=2_000.0),
        )
        pool = [(van, "depot_1"), (truck, "depot_2")]

        network_build_calls = []
        original_from_data = Network.from_data.__func__

        def counting_from_data(cls, *args, **kwargs):
            network_build_calls.append(1)
            return original_from_data(cls, *args, **kwargs)

        monkeypatch.setattr(Network, "from_data", classmethod(counting_from_data))

        instance = maker.generate_one(
            ScenarioSize.S,
            ScenarioType.RANDOM,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            ScenarioStress.NORMAL,
            context=ProblemContext.VRPB,
            nr_depots=2,
            agent_pool=pool,
            seed=5,
        )
        instance.solution.validate_solution_feasibility()

        # at least one probe (nr_agents=1, van-only, given round-robin
        # cycling starts with the pool's first entry) should have been
        # skipped before ever reaching Network.from_data
        fleet_growth_steps = instance.scenario.generation_data["fleet_growth_steps"]
        assert len(network_build_calls) < fleet_growth_steps + 1

    def test_final_outcome_unchanged_by_the_pre_check(self, maker) -> None:
        """
        Same generation result with the pre-check in place as recorded in
        the golden-seed history before this feature existed -- the check
        only makes doomed probes fail faster, it doesn't impact *which*
        fleet size ultimately succeeds or what gets generated.
        """
        van = FreightAgent(
            location=(0.0, 0.0),
            node_idx=0,
            load_model_in=LoadCapacityModel(min_load=0.0, max_load=400.0),
        )
        truck = FreightAgent(
            location=(0.0, 0.0),
            node_idx=0,
            mass_no_load=7_000.0,
            battery_capacity_kWh=210.0,
            load_model_in=LoadCapacityModel(min_load=0.0, max_load=2_000.0),
        )
        pool = [(van, "depot_1"), (truck, "depot_2")]
        instance = maker.generate_one(
            ScenarioSize.S,
            ScenarioType.RANDOM,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            ScenarioStress.NORMAL,
            context=ProblemContext.VRPB,
            nr_depots=2,
            agent_pool=pool,
            seed=5,
        )
        instance.solution.validate_solution_feasibility()
        assert instance.scenario.generation_data["nr_agents"] == 2
