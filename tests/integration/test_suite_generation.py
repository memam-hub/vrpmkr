"""
Integration tests: generate_suite (manifest shape, feasibility, reproducibility,
and combination coverage).
"""

import pytest

from evrpgen import InstanceMaker, ProblemContext, ScenarioSize

pytestmark = pytest.mark.integration


def test_suite_generates_one_row_per_scenario_all_feasible(tmp_path) -> None:
    maker = InstanceMaker(seed=123)
    manifest = maker.generate_suite(
        outdir=tmp_path / "suite",
        base_seed=123,
        per_size=6,
        sizes=[ScenarioSize.XS, ScenarioSize.S],
        plots=False,
        validate=True,
        context=ProblemContext.VRPMDP,
        nr_depots=2,
    )
    assert len(manifest) == 12
    assert all(row["feasible"] for row in manifest)
    assert (tmp_path / "suite").exists()


def test_suite_is_reproducible_given_same_base_seed(tmp_path) -> None:
    maker1 = InstanceMaker(seed=7)
    manifest1 = maker1.generate_suite(
        outdir=tmp_path / "suite1",
        base_seed=7,
        per_size=4,
        sizes=[ScenarioSize.XS],
        plots=False,
        validate=True,
        context=ProblemContext.VRPB,
    )
    maker2 = InstanceMaker(seed=7)
    manifest2 = maker2.generate_suite(
        outdir=tmp_path / "suite2",
        base_seed=7,
        per_size=4,
        sizes=[ScenarioSize.XS],
        plots=False,
        validate=True,
        context=ProblemContext.VRPB,
    )
    keys_to_compare = [
        "name",
        "seed",
        "nr_agents",
        "nr_requests",
        "attempts",
        "feasible",
    ]
    rows1 = [{k: row[k] for k in keys_to_compare} for row in manifest1]
    rows2 = [{k: row[k] for k in keys_to_compare} for row in manifest2]
    assert rows1 == rows2


def test_suite_covers_all_combination_dimensions(tmp_path) -> None:
    maker = InstanceMaker(seed=1)
    manifest = maker.generate_suite(
        outdir=tmp_path / "suite",
        base_seed=1,
        per_size=24,
        sizes=[ScenarioSize.XS],
        plots=False,
        validate=True,
        context=ProblemContext.DARP,
    )
    assert len({row["type"] for row in manifest}) == 3  # RANDOM/CLUSTERED/MIXED
    assert len({row["arrival"] for row in manifest}) == 2  # INCREASING/OVERLAPPING
    assert len({row["timing"] for row in manifest}) == 2  # TIGHT/LOOSE
    assert len({row["stress"] for row in manifest}) == 2  # NORMAL/STRESS
