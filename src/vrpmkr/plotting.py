"""
Solution plots: routes, timing, SoC, and load, for every problem context.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from . import style
from .core import FreightRequest, PassengerRequest
from .journey import RequestSolutionNode
from .network import NodeName, NodeType

if TYPE_CHECKING:
    from .solution import ProblemSolution


def _agent_soc_load_series(
    solution: ProblemSolution,
) -> tuple[dict[str, dict[str, list[float]]], float, float]:
    """
    Build, per agent, the (time, SoC) and (time, load) step series shared by
    plot_soc and plot_load, so the node-by-node walk over each route is done once.

    Returns:
        tuple: (series keyed by agent name, max time seen (min), max load seen).
    """
    series: dict[str, dict[str, list[float]]] = {}
    t_max = 0.0
    max_load = 1.0
    for a_name, agent_sol in solution.agent_journeys.items():
        if not agent_sol.nodes:
            continue
        t_soc: list[float] = []
        soc: list[float] = []
        t_load: list[float] = []
        load: list[float] = []
        for node in agent_sol.nodes:
            t_soc.extend([node.t_arr, node.t_dep])
            soc.extend([node.soc_arr, node.soc_dep])
            if node.type == NodeType.pickup:
                t_load.extend([node.t_arr, node.t_dep, node.t_dep])
                load.extend([node.load_arr, node.load_arr, node.load_dep])
            elif node.type == NodeType.delivery:
                t_load.extend([node.t_arr, node.t_arr, node.t_dep])
                load.extend([node.load_arr, node.load_dep, node.load_dep])
            elif isinstance(node, RequestSolutionNode):  # freight stop
                # this natively covers all p/d/d-p/m cases, but is a bit verbose
                request = solution.scenario.freight_request(node.request_name)
                t_mid = node.t_arr + request.service_time_delivery
                load_mid = node.load_arr - request.load_delivery
                t_load.extend([node.t_arr, t_mid, t_mid, node.t_dep, node.t_dep])
                load.extend(
                    [
                        node.load_arr,
                        node.load_arr,
                        load_mid,
                        load_mid,
                        node.load_dep,
                    ]
                )
            else:
                t_load.extend([node.t_arr, node.t_dep])
                load.extend([node.load_arr, node.load_dep])
            t_max = max(t_max, node.t_dep)
            max_load = max(max_load, node.load_arr, node.load_dep)
        series[a_name] = {
            "t_soc": t_soc,
            "soc": soc,
            "t_load": t_load,
            "load": load,
        }
    # small offsets to improve visibility
    t_max *= 1.02
    max_load *= 1.02
    return dict(sorted(series.items())), t_max, max_load


def plot_routes(
    solution: ProblemSolution,
    legend: bool = False,
    show: bool = True,
    outfile: str = "",
    numbers: bool | None = None,
) -> None:
    """
    Plot the network nodes and the agent routes, see Network.plot_route.

    Args:
        legend: Optional. Whether to create a legend for the plot. Default is False.
        show: Optional. Whether to show the plot. Default is True.
        outfile: File name to save plot figure. File is not created if empty.
        numbers: Optional. Whether to show the number of each place. By default, only
            with up to 15 requests.
    """
    agent_routes = dict(
        sorted(
            {a: journey.route for a, journey in solution.agent_journeys.items()}.items()
        )
    )
    solution.scenario.network.plot_route(
        agent_routes,
        title=f"Routes: {solution.scenario.spec.name}",
        legend=legend,
        show=show,
        outfile=outfile,
        stop_marks=solution.scenario.stop_marks,
        numbers=numbers,
    )


def _stops_open_all_day(solution: ProblemSolution) -> set[str]:
    """Names of the freight stops that are open from the start until the last one closes."""
    stops = {
        name: request
        for name, request in solution.scenario.requests.items()
        if isinstance(request, FreightRequest)
    }
    end = max((r.tw_late + r.service_time for r in stops.values()), default=0.0)
    return {
        name
        for name, r in stops.items()
        if r.tw_early <= 0.0 and r.tw_late + r.service_time > end - 1.0
    }


@style.plot_style()
def plot_timing(
    solution: ProblemSolution,
    default_id: int = 0,
    legend: bool = False,
    show: bool = True,
    outfile: str = "",
) -> None:
    """
    Plot a timing diagram: each request's pickup/delivery time windows as
    horizontal bars, overlaid with each agent's actual visit times as a
    connected line through the requests (and depots/stations) it visits.

    Args:
        default_id: Y-value used for non-location nodes (depot, station).
        legend: Optional. Whether to create a legend for the plot. Default is False.
        show: Optional. Whether to show the plot. Default is True.
        outfile: File name to save plot figure. File is not created if empty.
    """
    fig, ax = plt.subplots()
    fig.set_size_inches(18.5, 10.5, forward=True)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Request ID")
    ax.grid(True, alpha=0.5)
    ax.set_title(f"Timing: {solution.scenario.spec.name}", pad=12)

    requests = solution.scenario.requests
    window_marks: list[style.Mark] = []
    all_day = _stops_open_all_day(solution)
    for r_name, r in requests.items():
        if isinstance(r, PassengerRequest):
            windows = [
                (style.PICKUP, r.tw_pickup_early, r.tw_pickup_late),
                (style.DELIVERY, r.tw_delivery_early, r.tw_delivery_late),
            ]
        else:
            mark = style.stop_mark(r.load_pickup, r.load_delivery)
            windows = [(mark, r.tw_early, r.tw_late)]
        row = NodeName.index(r_name)
        for mark, early, late in windows:
            line = mark.window_style()
            if r_name in all_day:
                line["linewidth"] = 1.0
            ax.plot([early, late], [row, row], **line)
            if mark not in window_marks:
                window_marks.append(mark)

    t_max = 0.0
    for a_idx, (a_name, a_sol) in enumerate(
        dict(sorted(solution.agent_journeys.items())).items()
    ):
        pts_t, pts_y = [], []
        for node in a_sol.nodes:
            req_id = (
                NodeName.index(node.name)
                if node.type in (NodeType.pickup, NodeType.delivery, NodeType.freight)
                else default_id
            )
            pts_t.extend([node.t_arr, node.t_dep])
            pts_y.extend([req_id, req_id])
            t_max = max(t_max, node.t_dep)
        if pts_t:
            ax.plot(
                pts_t,
                pts_y,
                color=style.route_color(a_idx),
                marker="o",
                markersize=8,
                linewidth=2,
                label=a_name,
            )

    ax.set_ylim(-0.5, len(solution.scenario.requests) + 0.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=20, integer=True))
    tw_max = max(
        (r.tw_delivery_late if isinstance(r, PassengerRequest) else r.tw_late)
        for r in solution.scenario.requests.values()
    )
    t_max = 1.05 * max(tw_max, t_max)
    tick = max(10, int(round(t_max / 50) * 5))
    ax.set_xlim(0, t_max)
    ax.set_xticks(np.arange(0, t_max, tick))

    if legend:
        handles: list[Artist] = [
            Line2D([], [], label=f"{mark.label}: time window", **mark.window_style())
            for mark in window_marks
        ]
        if all_day:
            thin = Line2D([], [], color="k", linewidth=1.0, label="Open all day")
            handles.append(thin)
        style.add_legend(ax, handles + ax.get_legend_handles_labels()[0])

    if outfile:
        plt.savefig(outfile, bbox_inches="tight", dpi=300)
    if show:
        plt.show()
    plt.close()


@style.plot_style()
def plot_soc(
    solution: ProblemSolution,
    legend: bool = False,
    show: bool = True,
    outfile: str = "",
) -> None:
    """
    Plot SoC for all agents over time, along with the minimum allowed SoC.

    Args:
        legend: Optional. Whether to create a legend for the plot. Default is False.
        show: Optional. Whether to show the plot. Default is True.
        outfile: File name to save plot figure. File is not created if empty.
    """
    series, t_max, _ = _agent_soc_load_series(solution)

    # prepare figure and axis
    fig, ax = plt.subplots()
    fig.set_size_inches(18.5, 10.5, forward=True)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("SoC (%)")
    ax.grid(True, axis="x", alpha=0.5)
    ax.set_title(f"SoC: {solution.scenario.spec.name}", pad=12)
    ax.set_xlim(0, max(1.0, t_max))
    ax.set_ylim(0.0, 1.01)
    soc_min_values = sorted({a.soc_min for a in solution.scenario.agents.values()})
    ax.set_yticks(sorted({0.0, *soc_min_values, 0.5, 0.75, 1.0}))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, symbol=None))

    handles: list[Artist] = []
    # soc data
    for a_idx, (a_name, a_sol) in enumerate(series.items()):
        (h,) = ax.plot(
            a_sol["t_soc"],
            a_sol["soc"],
            color=style.route_color(a_idx),
            marker="o",
            markersize=6,
            linewidth=2,
            label=f"{a_name}",
        )
        handles.append(h)
    for soc_min in soc_min_values:
        min_line = ax.axhline(
            soc_min,
            c="k",
            alpha=0.7,
            ls="--",
            lw=3,
            label="min SoC" if len(soc_min_values) == 1 else "min SoC (per agent)",
        )
    handles.append(min_line)

    if legend:
        style.add_legend(ax, handles)

    if outfile:
        plt.savefig(outfile, bbox_inches="tight", dpi=300)
    if show:
        plt.show()
    plt.close()


@style.plot_style()
def plot_load(
    solution: ProblemSolution,
    legend: bool = False,
    show: bool = True,
    outfile: str = "",
) -> None:
    """
    Plot the load of all agents over time.

    Args:
        legend: Optional. Whether to create a legend for the plot. Default is False.
        show: Optional. Whether to show the plot. Default is True.
        outfile: File name to save plot figure. File is not created if empty.
    """
    series, t_max, max_load = _agent_soc_load_series(solution)
    load_unit = next(iter(solution.scenario.agents.values())).LOAD_UNIT_LABEL

    # prepare figure and axis
    fig, ax = plt.subplots()
    fig.set_size_inches(18.5, 10.5, forward=True)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel(f"Load ({load_unit})")
    ax.grid(True, axis="x", alpha=0.5)
    ax.set_title(f"Load: {solution.scenario.spec.name}", pad=12)
    ax.set_xlim(0, max(1.0, t_max))
    ax.set_ylim(-0.1, max_load)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))

    handles: list[Artist] = []
    # load data
    for a_idx, (a_name, a_sol) in enumerate(series.items()):
        (h,) = ax.plot(
            a_sol["t_load"],
            a_sol["load"],
            color=style.route_color(a_idx),
            marker="o",
            markersize=6,
            linewidth=2,
            label=f"{a_name}",
        )
        handles.append(h)

    if legend:
        style.add_legend(ax, handles)

    if outfile:
        plt.savefig(outfile, bbox_inches="tight", dpi=300)
    if show:
        plt.show()
    plt.close()
