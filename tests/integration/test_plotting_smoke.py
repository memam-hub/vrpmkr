"""Integration tests: all plots can be drawn. What they look like is only checked by eye."""

import functools

import matplotlib.pyplot as plt
import pytest
from conftest import ORIGIN, generate, town_map

from vrpmkr import (
    FreightAgent,
    FreightRequest,
    ProblemContext,
    ProblemInstance,
    ScenarioSize,
    style,
)
from vrpmkr.journey import RequestSolutionNode
from vrpmkr.network import NodeName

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
        (ProblemContext.DARP, {"Pickup: time window", "Delivery: time window"}),
        (ProblemContext.VRPL, {"Delivery: time window"}),
        (ProblemContext.VRPB, {"Pickup: time window"}),
        (ProblemContext.VRPMDP, {"Pickup and delivery: time window"}),
    ],
)
def test_legend_names_the_time_windows(maker, axes, context, expected) -> None:
    solution = generate(maker, context=context).solution
    legend = axes(solution.plot_timing).get_legend()
    labels = {text.get_text() for text in legend.get_texts()}
    assert {label for label in labels if label.endswith("time window")} == expected


@pytest.mark.parametrize("context", [ProblemContext.DARP, ProblemContext.VRPL])
def test_time_windows_are_in_the_row_of_their_request(maker, axes, context) -> None:
    """The rows followed the order of storage, which differs from the numbers."""
    solution = generate(maker, ScenarioSize.S, context).solution
    names = list(solution.scenario.requests)
    if context == ProblemContext.VRPL:
        assert names != sorted(names, key=NodeName.index)
    drawn = {
        (row[0], *times)
        for line in axes(solution.plot_timing).get_lines()
        for times, row in [line.get_data()]
        if len(times) == 2
    }
    for name, request in solution.scenario.requests.items():
        if isinstance(request, FreightRequest):
            windows = [(request.tw_early, request.tw_late)]
        else:
            windows = [
                (request.tw_pickup_early, request.tw_pickup_late),
                (request.tw_delivery_early, request.tw_delivery_late),
            ]
        for window in windows:
            assert (NodeName.index(name), *window) in drawn


@pytest.mark.parametrize("context", [ProblemContext.DARP, ProblemContext.VRPPD])
def test_stops_have_the_color_of_their_vehicle(maker, axes, context) -> None:
    instance = generate(maker, ScenarioSize.M, context)
    colors = {
        tuple(line.get_data()[0]) + tuple(line.get_data()[1]): color
        for line in axes(instance.solution.plot_routes).get_lines()
        if (color := line.get_markerfacecolor()) and line.get_linestyle() == "None"
    }
    journeys = sorted(instance.solution.agent_journeys.items())
    for i, (_, journey) in enumerate(journeys):
        for node in journey.nodes:
            is_stop = isinstance(node, RequestSolutionNode)
            color = style.route_color(i) if is_stop else style.PLACE_COLOR
            assert colors[tuple(node.location)] == color


@pytest.mark.parametrize(
    ("size", "numbers", "expected"),
    [
        (ScenarioSize.S, None, True),
        (ScenarioSize.S, False, False),
        (ScenarioSize.M, None, False),
        (ScenarioSize.M, True, True),
    ],
)
def test_only_small_instances_have_numbers(
    maker, axes, size, numbers, expected
) -> None:
    instance = generate(maker, size)
    for plot in (instance.scenario.plot_network, instance.solution.plot_routes):
        texts = axes(functools.partial(plot, numbers=numbers)).texts
        assert bool(texts) == expected


@pytest.mark.parametrize("streets", [None, "small_town"])
def test_legends_are_outside_of_the_plots(maker, axes, streets) -> None:
    town = None if streets is None else town_map(streets)
    instance = generate(maker, streets=town)
    solution = instance.solution
    for plot in (
        instance.scenario.plot_network,
        solution.plot_routes,
        solution.plot_timing,
        solution.plot_soc,
        solution.plot_load,
    ):
        ax = axes(plot)
        ax.figure.canvas.draw()
        assert ax.get_legend().get_window_extent().x0 >= ax.get_window_extent().x1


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
