"""
Measure the time, attempts, and fleet that the instances of each size need.

Generates rides (DARP) and freight deliveries (VRPL) for every size, without streets and on
one old town. The time is split into four steps: the street map, the requests with depots
and stations, the distances and travel times between them, and the solution. The last two
are repeated for every fleet size that the generator tries. Saves to output/:
  - data/suite_metrics.md: a table per kind of request
  - data/suite_metrics.json: one row per instance
  - figures/fleet_growth.png and figures/generation_times.png

Takes about 20 minutes. Run: python benchmarks/suite_metrics.py
"""

import itertools
import json
import os
import statistics
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from vrpmkr import (
    ConstructiveHeuristic,
    InstanceMaker,
    Network,
    ProblemContext,
    ScenarioArrival,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
    TownStyle,
)

_FAST = os.environ.get("VRPMKR_BENCHMARK_FAST") == "1"
SIZES = [size for size in ScenarioSize if size != ScenarioSize.CUSTOM]
if _FAST:
    SIZES = SIZES[:3]
NR_INSTANCES = 2 if _FAST else 12  # every combination of settings once
KINDS = {"Rides": ProblemContext.DARP, "Freight stops": ProblemContext.VRPL}
STEPS = ("requests", "distances", "solution")
OUTDIR = Path(__file__).parent / "output"

seconds: Counter[str] = Counter()


def measure_time_of(owner: type, name: str, step: str) -> None:
    """Add the time of all calls of a method to a step."""
    method = getattr(owner, name)

    def _timed(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return method(*args, **kwargs)
        finally:
            seconds[step] += time.perf_counter() - start

    is_bound = hasattr(method, "__self__")  # a class method
    setattr(owner, name, staticmethod(_timed) if is_bound else _timed)


def combinations() -> list[tuple[ScenarioType, ScenarioArrival, ScenarioTiming]]:
    """All settings of a scenario, with tight and loose time windows in turn."""
    return list(itertools.product(ScenarioType, ScenarioArrival, ScenarioTiming))


def generate_all() -> tuple[list[dict[str, Any]], float]:
    """Return a row per instance, and the time for the map."""
    for name in ("sample_requests", "sample_stations", "sample_depots"):
        measure_time_of(InstanceMaker, name, "requests")
    measure_time_of(Network, "from_data", "distances")
    measure_time_of(ConstructiveHeuristic, "solve", "solution")
    start = time.perf_counter()
    old_town = TownStyle.old_town().make_map(seed=1)
    map_time = time.perf_counter() - start
    rows = []
    for (kind, context), streets, size in itertools.product(
        KINDS.items(), (None, old_town), SIZES
    ):
        for i, settings in enumerate(combinations()[:NR_INSTANCES]):
            seconds.clear()
            start = time.perf_counter()
            instance = InstanceMaker(seed=3_407 + i).generate_one(
                size, *settings, context=context, streets=streets
            )
            data = instance.scenario.generation_data
            rows.append(
                {
                    "kind": kind,
                    "streets": streets is not None,
                    "size": str(size),
                    "timing": str(settings[2]),
                    "requests": data["nr_requests"],
                    "agents": data["nr_agents"],
                    "attempts": data["attempt"] + 1,
                    "total_s": time.perf_counter() - start,
                }
                | {f"{step}_s": seconds[step] for step in STEPS}
            )
        print(f"{kind}, {size}, {'old town' if streets else 'no streets'}: done")
    return rows, map_time


def mean(rows: list[dict[str, Any]], key: str, **where: Any) -> float:
    """Mean of a value over all rows with the given properties."""
    return statistics.mean(
        row[key] for row in rows if all(row[k] == v for k, v in where.items())
    )


def tables(rows: list[dict[str, Any]], map_time: float) -> str:
    """One Markdown table per kind of request."""
    lines = []
    for kind in KINDS:
        lines += [
            (
                f"| {kind} | Mean number | Vehicles, TIGHT | Vehicles, LOOSE "
                "| Total, no streets (s) | Total, old town (s) | Requests (s) "
                "| Distances (s) | Solution (s) |"
            ),
            "|---" * 9 + "|",
        ]
        for size in map(str, SIZES):
            line = {"kind": kind, "size": size, "streets": False}
            town = line | {"streets": True}
            values = [
                f"{mean(rows, 'requests', **line):.0f}",
                f"{mean(rows, 'agents', **line, timing='T'):.1f}",
                f"{mean(rows, 'agents', **line, timing='L'):.1f}",
                f"{mean(rows, 'total_s', **line):.2f}",
                f"{mean(rows, 'total_s', **town):.2f}",
                *(f"{mean(rows, f'{step}_s', **town):.2f}" for step in STEPS),
            ]
            lines.append(f"| {size} | {' | '.join(values)} |")
        lines.append("")
    first = sum(row["attempts"] == 1 for row in rows)
    lines += [
        f"First attempt: {first} of {len(rows)} instances.",
        f"The map took {map_time:.1f} s, once.",
    ]
    return "\n".join(lines) + "\n"


def draw(
    path: Path,
    y_label: str,
    curves: dict[str, Callable[[str, str], float]],
    rows: list[dict[str, Any]],
) -> None:
    """
    Draw values against the number of requests, with one panel per kind of request.

    Args:
        path: File to save.
        y_label: Label of the values.
        curves: Function of the kind of request and the size, by name.
        rows: A row per instance.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    styles = ("o-", "s--", "^:", "D-.", "v-")
    for ax, kind in zip(axes, KINDS, strict=True):
        x = [mean(rows, "requests", kind=kind, size=str(s)) for s in SIZES]
        for (name, value), style in zip(curves.items(), styles, strict=False):
            ax.plot(x, [value(kind, str(s)) for s in SIZES], style, label=name)
        ax.set(xscale="log", yscale="log", title=kind, xlabel="Number of requests")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(y_label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncols=len(labels), frameon=False
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved {path.name} to {path.parent}/")


def main() -> None:
    rows, map_time = generate_all()
    text = tables(rows, map_time)
    print(text)
    (OUTDIR / "data").mkdir(parents=True, exist_ok=True)
    (OUTDIR / "data" / "suite_metrics.md").write_text(text, encoding="utf-8")
    (OUTDIR / "data" / "suite_metrics.json").write_text(json.dumps(rows, indent=1))
    draw(
        OUTDIR / "figures" / "fleet_growth.png",
        "Number of vehicles",
        {
            label: lambda kind, size, timing=timing: mean(
                rows, "agents", kind=kind, size=size, streets=False, timing=timing
            )
            for label, timing in (("Tight windows", "T"), ("Loose windows", "L"))
        },
        rows,
    )
    steps = {"Requests and stations": "requests", "Distances": "distances"}
    steps |= {"Solution": "solution", "Total": "total"}
    draw(
        OUTDIR / "figures" / "generation_times.png",
        "Time per instance on an old town (s)",
        {
            label: lambda kind, size, step=step: mean(
                rows, f"{step}_s", kind=kind, size=size, streets=True
            )
            for label, step in steps.items()
        },
        rows,
    )


if __name__ == "__main__":
    main()
