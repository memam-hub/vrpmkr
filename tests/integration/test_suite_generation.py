"""
Integration tests: generate_suite (manifest shape, feasibility, reproducibility,
and combination coverage).
"""

from pathlib import Path

import pytest

from vrpmkr import InstanceMaker, ProblemContext, ScenarioSize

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
    first, second = (
        InstanceMaker(seed=7).generate_suite(
            outdir=tmp_path / name,
            base_seed=7,
            per_size=4,
            sizes=[ScenarioSize.XS],
            plots=False,
            context=ProblemContext.VRPB,
        )
        for name in ("first", "second")
    )
    for row, other in zip(first, second, strict=True):
        assert (tmp_path / "first" / Path(row["instance_file"]).name).read_bytes() == (
            tmp_path / "second" / Path(other["instance_file"]).name
        ).read_bytes()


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
