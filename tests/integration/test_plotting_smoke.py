"""
Integration tests: plotting smoke tests.
Only assert that plotting runs without raising and produces a non-empty file --
see TESTING_PLAN.md Sec.4.2.5. Also covers three plotting bugs found during
development for freight/mixed-fleet contexts (legend label, y-axis tick count,
soc_min line handling).
"""

import pytest

from evrpgen import (
    FreightAgent,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)

pytestmark = pytest.mark.integration


def _assert_saved(path) -> None:
    assert path.exists()
    assert path.stat().st_size > 0


@pytest.mark.parametrize("context", list(ProblemContext))
def test_all_plots_run_for_every_context(maker, tmp_path, context) -> None:
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=context,
    )
    net_path = tmp_path / f"{context.value}_network.png"
    routes_path = tmp_path / f"{context.value}_routes.png"
    timing_path = tmp_path / f"{context.value}_timing.png"
    soc_path = tmp_path / f"{context.value}_soc.png"
    load_path = tmp_path / f"{context.value}_load.png"

    instance.scenario.plot_network(show=False, outfile=str(net_path))
    instance.solution.plot_routes(show=False, outfile=str(routes_path))
    instance.solution.plot_timing(legend=True, show=False, outfile=str(timing_path))
    instance.solution.plot_soc(legend=True, show=False, outfile=str(soc_path))
    instance.solution.plot_load(legend=True, show=False, outfile=str(load_path))

    for path in (net_path, routes_path, timing_path, soc_path, load_path):
        _assert_saved(path)


def test_plot_timing_legend_says_stop_tw_for_freight(maker, monkeypatch) -> None:
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=ProblemContext.VRPMDP,
    )
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "close", lambda *a, **k: None)
    instance.solution.plot_timing(legend=True, show=False, outfile="")
    fig = plt.gcf()
    ax = fig.axes[0]
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "Freight-stop TW" in labels
    assert "Pickup TW" not in labels
    assert "Delivery TW" not in labels
    plt.close(fig)


def test_plot_load_y_tick_count_is_bounded_for_freight_kg_loads(maker, monkeypatch):
    """
    Regression guard: plot_load used to set one y-tick per integer unit, which
    is fine for <=8 passengers but produced ~1200 ticks for kg-scale freight
    loads.
    """
    instance = maker.generate_one(
        ScenarioSize.S,
        ScenarioType.RANDOM,
        ScenarioArrival.INCREASING,
        ScenarioTiming.LOOSE,
        ScenarioStress.NORMAL,
        context=ProblemContext.VRPB,
    )
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "close", lambda *a, **k: None)
    instance.solution.plot_load(legend=True, show=False, outfile="")
    fig = plt.gcf()
    ax = fig.axes[0]
    assert len(ax.get_yticks()) <= 12
    plt.close(fig)


def test_plot_soc_does_not_raise_with_mixed_fleet_soc_min(maker) -> None:
    """
    Regression guard: plot_soc used to unpack a set of soc_min values
    positionally into axhline(*soc_min, ...), which broke for a mixed fleet with
    differing soc_min per agent.
    """
    van = FreightAgent(location=(0.0, 0.0), node_idx=0, soc_min=0.2)
    truck = FreightAgent(location=(0.0, 0.0), node_idx=0, soc_min=0.35)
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
    instance.solution.plot_soc(legend=True, show=False, outfile="")  # must not raise


def test_plot_cluster_diagnostic_normal_stress(maker) -> None:
    """
    Smoke test: _plot_cluster_diagnostic must run without raising for both
    stress levels -- it's a manual/interactive diagnostic tool (see its own
    docstring), so this is the only automated coverage it gets.
    """
    from evrpgen.generator import ScenarioStress, ScenarioType

    maker._plot_cluster_diagnostic(
        type=ScenarioType.CLUSTERED,
        stress=ScenarioStress.NORMAL,
        nr_requests=15,
        nr_depots=1,
        nr_samples=2,
        nr_draws=50,
        base_seed=1,
        show=False,
        outfile="",
    )
    maker._plot_cluster_diagnostic(
        type=ScenarioType.CLUSTERED,
        stress=ScenarioStress.STRESS,
        nr_requests=15,
        nr_depots=1,
        nr_samples=2,
        nr_draws=50,
        base_seed=1,
        show=False,
        outfile="",
    )
    maker._plot_cluster_diagnostic(
        type=ScenarioType.MIXED,
        stress=ScenarioStress.NORMAL,
        nr_requests=15,
        nr_depots=1,
        nr_samples=2,
        nr_draws=50,
        base_seed=1,
        show=False,
        outfile="",
    )
