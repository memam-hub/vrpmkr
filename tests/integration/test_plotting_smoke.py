"""Integration tests: all plots can be drawn. What they look like is only checked by eye."""

import matplotlib.pyplot as plt
import pytest
from conftest import ORIGIN, generate

from vrpmkr import FreightAgent, ProblemContext, ProblemInstance, ScenarioType

pytestmark = pytest.mark.integration


@pytest.fixture
def axes(monkeypatch):
    """Return the axes that a plotting function draws, before it closes the figure."""

    def _axes(plot) -> plt.Axes:
        with monkeypatch.context() as patch:
            patch.setattr(plt, "close", lambda *args: None)
            plot(legend=True, show=False, outfile="")
        figure = plt.gcf()
        plt.close(figure)
        return figure.axes[0]

    return _axes


@pytest.mark.parametrize("context", list(ProblemContext))
def test_all_plots_run_for_every_context(maker, tmp_path, context) -> None:
    instance = generate(maker, context=context)
    solution = instance.solution
    for plot in (
        instance.scenario.plot_network,
        solution.plot_routes,
        solution.plot_timing,
        solution.plot_soc,
        solution.plot_load,
    ):
        path = tmp_path / f"{plot.__name__}.png"
        plot(show=False, outfile=str(path))
        assert path.stat().st_size > 0


@pytest.mark.parametrize(
    ("context", "expected"),
    [
        (ProblemContext.DARP, {"Pickup TW", "Delivery TW"}),
        (ProblemContext.VRPMDP, {"Freight-stop TW"}),
    ],
)
def test_legend_names_the_time_windows(maker, axes, context, expected) -> None:
    solution = generate(maker, context=context).solution
    legend = axes(solution.plot_timing).get_legend()
    labels = {text.get_text() for text in legend.get_texts()}
    assert {label for label in labels if label.endswith("TW")} == expected


def test_loads_in_kg_do_not_get_one_tick_each(maker, axes) -> None:
    solution = generate(maker, context=ProblemContext.VRPB).solution
    assert len(axes(solution.plot_load).get_yticks()) <= 12


def test_agents_can_differ_in_their_minimum_charge(maker, axes) -> None:
    pool = [
        (FreightAgent(**ORIGIN, soc_min=0.2), "depot_1"),
        (FreightAgent(**ORIGIN, soc_min=0.35), "depot_2"),
    ]
    instance: ProblemInstance = generate(
        maker, context=ProblemContext.VRPB, nr_depots=2, agent_pool=pool
    )
    axes(instance.solution.plot_soc)


@pytest.mark.parametrize("spatial_type", [ScenarioType.CLUSTERED, ScenarioType.MIXED])
def test_clusters_can_be_plotted(maker, spatial_type) -> None:
    maker._plot_cluster_diagnostic(
        type=spatial_type,
        nr_requests=15,
        nr_depots=1,
        nr_samples=2,
        nr_draws=50,
        base_seed=1,
        show=False,
        outfile="",
    )
