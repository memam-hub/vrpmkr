"""
Spatial-family illustration script. Generates a single representative instance
per spatial family (RANDOM, CLUSTERED, MIXED) with generate_one -- a single
illustrative instance per family is the right (not the suite) API for this.

Run: python benchmarks/generate_spatial_families.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from evrpgen import (
    InstanceMaker,
    NodeType,
    ScenarioArrival,
    ScenarioSize,
    ScenarioStress,
    ScenarioTiming,
    ScenarioType,
)

OUTDIR = Path(__file__).parent / "output" / "figures"
plt.rcParams.update(
    {"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 160}
)

LABELS = {
    ScenarioType.RANDOM: "Random (R)",
    ScenarioType.CLUSTERED: "Clustered (C)",
    ScenarioType.MIXED: "Mixed (M)",
}


def make_spatial_families_figure() -> None:
    maker = InstanceMaker(seed=42)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5))
    h_color, h_marker = "tab:gray", "o"
    p_color, p_marker = "tab:blue", "s"
    d_color, d_marker = "tab:purple", "s"
    s_color, s_marker = "tab:red", "p"
    for ax, stype in zip(
        axes, [ScenarioType.RANDOM, ScenarioType.CLUSTERED, ScenarioType.MIXED]
    ):
        instance = maker.generate_one(
            ScenarioSize.L,
            stype,
            ScenarioArrival.INCREASING,
            ScenarioTiming.LOOSE,
            ScenarioStress.NORMAL,
            seed=7,
            index=1,
        )
        scenario = instance.scenario
        for dp in scenario.depots.values():
            ax.scatter(
                *dp.location,
                c=h_color,
                marker=h_marker,
                s=55,
                zorder=5,
                edgecolor="k",
                linewidth=0.6,
            )
        for r_name in scenario.requests:
            r_nodes = scenario.network.node_by_creator[r_name]
            p = next(n for n in r_nodes if n.type == NodeType.pickup)
            d = next(n for n in r_nodes if n.type == NodeType.delivery)
            ax.scatter(
                *p.location,
                c=p_color,
                marker=p_marker,
                s=22,
                zorder=3,
                edgecolor="k",
                linewidth=0.5,
            )
            ax.scatter(
                *d.location,
                c=d_color,
                marker=d_marker,
                s=22,
                zorder=3,
                edgecolor="k",
                linewidth=0.5,
            )
        for cs in scenario.stations.values():
            ax.scatter(
                *cs.location,
                c=s_color,
                marker=s_marker,
                s=55,
                zorder=4,
                edgecolor="k",
                linewidth=0.5,
            )
        ax.set_title(LABELS[stype])
        ax.set_xlabel("x (m)")
        edge_pad = 500
        ax.set_xlim(maker._grid_min - edge_pad, maker._grid_max + edge_pad)
        ax.set_ylim(maker._grid_min - edge_pad, maker._grid_max + edge_pad)
    axes[0].set_ylabel("y (m)")
    handles = [
        Line2D(
            [0],
            [0],
            marker=h_marker,
            color="w",
            markerfacecolor=h_color,
            markersize=7,
            label="Hub",
        ),
        Line2D(
            [0],
            [0],
            marker=p_marker,
            color="w",
            markerfacecolor=p_color,
            markersize=7,
            label="Pickup",
        ),
        Line2D(
            [0],
            [0],
            marker=d_marker,
            color="w",
            markerfacecolor=d_color,
            markersize=9,
            label="Delivery",
        ),
        Line2D(
            [0],
            [0],
            marker=s_marker,
            color="w",
            markerfacecolor=s_color,
            markersize=8,
            label="Station",
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{OUTDIR}/spatial_families.png", bbox_inches="tight")
    plt.close(fig)
    print(f"saved spatial_families.png to {OUTDIR}/")


if __name__ == "__main__":
    make_spatial_families_figure()
