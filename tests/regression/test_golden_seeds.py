"""
Regression tests: golden-seed snapshots and reproducibility.

Golden values below were recorded once against a known-good run. An unexplained
diff here is a regression by definition; a deliberate diff (e.g., a considered
change to default agent specs, request sampling, or the heuristic) should update
these values with a CHANGELOG note explaining why.
"""

import pytest

from vrpmkr import (
    InstanceMaker,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)
from vrpmkr.instance import ProblemInstance

pytestmark = pytest.mark.regression

# (context, size, seed) -> (nr_agents, nr_requests, objective, status)
GOLDEN_SEEDS = {
    (ProblemContext.DARP, ScenarioSize.XS, 42): (2, 3, 123.14604578002167, "Feasible"),
    (ProblemContext.VRPB, ScenarioSize.XS, 42): (1, 6, 102.68202019218616, "Feasible"),
    (ProblemContext.VRPL, ScenarioSize.XS, 42): (1, 6, 102.68202019218616, "Feasible"),
    (ProblemContext.VRPMDP, ScenarioSize.XS, 42): (
        3,
        11,
        238.36523939036988,
        "Feasible",
    ),
    (ProblemContext.VRPPD, ScenarioSize.XS, 42): (1, 6, 85.66643217657747, "Feasible"),
}


def _generate(context, size, seed) -> ProblemInstance:
    maker = InstanceMaker(seed=seed)
    return maker.generate_one(
        size,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=context,
        seed=seed,
    )


@pytest.mark.parametrize("key", list(GOLDEN_SEEDS))
def test_golden_seed_matches_recorded_snapshot(key) -> None:
    context, size, seed = key
    nr_agents, nr_requests, objective, status = GOLDEN_SEEDS[key]
    instance = _generate(context, size, seed)
    g = instance.scenario.generation_data
    assert g["nr_agents"] == nr_agents
    assert g["nr_requests"] == nr_requests
    assert instance.solution.solution_info.objective == pytest.approx(objective)
    assert str(instance.solution.solution_info.status) == status


@pytest.mark.parametrize("key", list(GOLDEN_SEEDS))
def test_golden_seed_is_stable_across_two_runs(key) -> None:
    """
    A stronger, self-contained companion to the pinned-snapshot test above:
    the same (context, size, seed) must produce byte-identical to_dict() output
    for both scenario and solution, run twice in the same process.
    """
    context, size, seed = key
    instance1 = _generate(context, size, seed)
    instance2 = _generate(context, size, seed)
    assert instance1.scenario.to_dict() == instance2.scenario.to_dict()
    assert instance1.solution.to_dict() == instance2.solution.to_dict()


class TestReproducibility:
    def test_fresh_instance_makers_reproduce_identical_output(self) -> None:
        instance1 = InstanceMaker(seed=99).generate_one(
            ScenarioSize.S,
            ScenarioType.CLUSTERED,
            ScenarioArrival.OVERLAPPING,
            ScenarioTiming.TIGHT,
            ScenarioStress.NORMAL,
            context=ProblemContext.VRPMDP,
        )
        instance2 = InstanceMaker(seed=99).generate_one(
            ScenarioSize.S,
            ScenarioType.CLUSTERED,
            ScenarioArrival.OVERLAPPING,
            ScenarioTiming.TIGHT,
            ScenarioStress.NORMAL,
            context=ProblemContext.VRPMDP,
        )
        assert instance1.scenario.to_dict() == instance2.scenario.to_dict()
        assert instance1.solution.to_dict() == instance2.solution.to_dict()

    def test_suite_reproducible_across_makers(self, tmp_path) -> None:
        manifest1 = InstanceMaker(seed=5).generate_suite(
            outdir=tmp_path / "s1",
            base_seed=5,
            per_size=3,
            sizes=[ScenarioSize.XS],
            plots=False,
            validate=True,
            context=ProblemContext.DARP,
        )
        manifest2 = InstanceMaker(seed=5).generate_suite(
            outdir=tmp_path / "s2",
            base_seed=5,
            per_size=3,
            sizes=[ScenarioSize.XS],
            plots=False,
            validate=True,
            context=ProblemContext.DARP,
        )
        keys = ["name", "seed", "nr_agents", "nr_requests", "attempts"]
        rows1 = [{k: r[k] for k in keys} for r in manifest1]
        rows2 = [{k: r[k] for k in keys} for r in manifest2]
        assert rows1 == rows2


# Additive golden-seed coverage for CLUSTERED/MIXED spatial families and
# zero-station scenarios. Kept as separate dicts/tests rather than combined
# with GOLDEN_SEEDS/_generate above, so that this does not perturb the
# existing RANDOM-only parametrization at all.
SPATIAL_GOLDEN_SEEDS = {
    (ProblemContext.DARP, ScenarioSize.XS, ScenarioType.CLUSTERED, 42): (
        2,
        3,
        130.33151059683297,
        "Feasible",
    ),
    (ProblemContext.VRPB, ScenarioSize.XS, ScenarioType.CLUSTERED, 42): (
        1,
        6,
        74.56968062519763,
        "Feasible",
    ),
    (ProblemContext.DARP, ScenarioSize.XS, ScenarioType.MIXED, 42): (
        1,
        3,
        67.12446341646714,
        "Feasible",
    ),
    (ProblemContext.VRPB, ScenarioSize.XS, ScenarioType.MIXED, 42): (
        1,
        6,
        96.53410288643153,
        "Feasible",
    ),
}


@pytest.mark.parametrize("key", list(SPATIAL_GOLDEN_SEEDS))
def test_spatial_golden_seed_matches_recorded_snapshot(key) -> None:
    context, size, spatial_type, seed = key
    nr_agents, nr_requests, objective, status = SPATIAL_GOLDEN_SEEDS[key]
    maker = InstanceMaker(seed=seed)
    instance = maker.generate_one(
        size,
        spatial_type,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=context,
        seed=seed,
    )
    g = instance.scenario.generation_data
    assert g["nr_agents"] == nr_agents
    assert g["nr_requests"] == nr_requests
    assert instance.solution.solution_info.objective == pytest.approx(objective)
    assert str(instance.solution.solution_info.status) == status


ZERO_STATION_GOLDEN_SEED = {
    "custom_counts": {"max_agents": 3, "requests": 4, "stations": 0, "duplicates": 0},
    "context": ProblemContext.DARP,
    "seed": 42,
    "nr_agents": 2,
    "nr_requests": 4,
    "objective": 132.62778544138843,
    "status": "Feasible",
}


def test_zero_station_golden_seed_matches_recorded_snapshot() -> None:
    """
    A scenario with stations=0 -- agents can must return to their corresponding
    depots (end trip) after energy depletion, i.e., the hub-round-trip-only
    heuristic tier. Confirms zero-CS generation stays reproducible.
    """
    spec = ZERO_STATION_GOLDEN_SEED
    maker = InstanceMaker(seed=spec["seed"])
    instance = maker.generate_one(
        ScenarioSize.CUSTOM,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=spec["context"],
        seed=spec["seed"],
        custom_counts=spec["custom_counts"],
    )
    assert len(instance.scenario.stations) == 0
    g = instance.scenario.generation_data
    assert g["nr_agents"] == spec["nr_agents"]
    assert g["nr_requests"] == spec["nr_requests"]
    assert instance.solution.solution_info.objective == pytest.approx(spec["objective"])
    assert str(instance.solution.solution_info.status) == spec["status"]
    instance.solution.validate_solution_feasibility()
