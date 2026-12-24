"""
Suite-level generation-efficiency and fleet-growth metrics script.

Generated figures here are aggregate, suite-level analyses, so they are built
from a single generate_suite() run per size tier -- not a hand-rolled loop over
over generate_one() -- covering every scenario size from XS through XXL. Also,
per_size is tiered (smaller for the more expensive L/XL/XXL sizes, whose dynamic
fleet-growth construction can require many constructive-heuristic retries)
to keep total runtime bounded while still exercising every size and, with the
generate_suite's shuffled combination order, we achieve a representative spread of
type/load/timing/stress even when per_size < 24 (number of possible combinations).

Since this runs generate_suite() across every scenario size (XS through XXL),
it is genuinely expensive. Run manually, when you want to regenerate the
figures/tables for different settings/suite sizes.

Produces:
  output/figures/generation_efficiency.png
  output/figures/fleet_growth.png
  output/data/suite_manifest.json  -- the full merged manifest (all sizes)
  output/suite/<size>/             -- per-scenario JSON + plots, from generate_suite

Run: python benchmarks/suite_metrics.py
"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vrpmkr import (
    InstanceMaker,
    ScenarioSize,
    ScenarioTiming,
    ScenarioType,
)

_FAST = os.environ.get("VRPMKR_BENCHMARK_FAST") == "1"


# per_size tiers: XS/S/M are cheap (full 24-combo coverage); L/XL/XXL are more
# expensive under dynamic fleet growth, so per_size is reduced (the shuffled
# combo order in generate_suite still gives representative coverage).
# Also, simplify the suite when running the CI tests.
PER_SIZE = {
    ScenarioSize.XS: 4 if _FAST else 24,
    ScenarioSize.S: 4 if _FAST else 24,
    ScenarioSize.M: 4 if _FAST else 24,
    ScenarioSize.L: 3 if _FAST else 16,
    ScenarioSize.XL: 2 if _FAST else 8,
    ScenarioSize.XXL: 2 if _FAST else 8,
}

OUTDIR = Path(__file__).parent / "output"
FIG_DIR = OUTDIR / "figures"
DATA_DIR = OUTDIR / "data"
SUITE_DIR = OUTDIR / "suite"

LABELS = {
    ScenarioType.RANDOM: "Random (R)",
    ScenarioType.CLUSTERED: "Clustered (C)",
    ScenarioType.MIXED: "Mixed (M)",
}


# ---------------------------------------------------------------------------
# Suite generation: ALL sizes XS..XXL, via generate_suite (not generate_one
# in a loop). Every generated instance is validated by generate_suite itself
# (validate=True, the default).
# ---------------------------------------------------------------------------
def run_full_suite() -> list[dict]:
    base_seed = 3_407
    maker = InstanceMaker(seed=base_seed)
    manifest: list[dict] = []
    for size in ScenarioSize:
        if size == ScenarioSize.CUSTOM:
            continue
        rows = maker.generate_suite(
            str(SUITE_DIR / size.value),
            base_seed=base_seed,
            per_size=PER_SIZE[size],
            sizes=[size],
            plots=not _FAST,
            validate=True,
        )
        manifest.extend(rows)
    nr_infeasible = sum(1 for row in manifest if not row["feasible"])
    print(
        f"\nTotal generated & validated: {len(manifest)}; infeasible: {nr_infeasible}"
    )
    assert nr_infeasible == 0, "generate_suite reported infeasible/invalid instances"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / "suite_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, default=str)
    return manifest


# ---------------------------------------------------------------------------
# Generation efficiency (mean attempts-to-accept), marginalized over
# size/load/stress, by spatial family and timing regime.
# ---------------------------------------------------------------------------
def make_generation_efficiency_figure(manifest: list[dict]) -> dict:
    results = {}
    for stype in ScenarioType:
        for timing in ScenarioTiming:
            rows = [
                row
                for row in manifest
                if row["type"] == stype.value and row["timing"] == timing.value
            ]
            attempts = [row["attempts"] for row in rows]
            times_ms = [row["generation_time_s"] * 1000 for row in rows]
            results[(stype, timing)] = {
                "n": len(rows),
                "mean_attempts": float(np.mean(attempts)),
                "std_attempts": float(np.std(attempts)),
                "mean_time_ms": float(np.mean(times_ms)),
            }

    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.35
    x = np.arange(len(ScenarioType))
    for j, timing in enumerate(ScenarioTiming):
        means = [results[(stype, timing)]["mean_attempts"] for stype in ScenarioType]
        stds = [results[(stype, timing)]["std_attempts"] for stype in ScenarioType]
        ax.bar(
            x + (j - 0.5) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            label="Tight" if timing == ScenarioTiming.TIGHT else "Loose",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[s] for s in ScenarioType])
    ax.set_ylabel("Mean attempts to acceptance")
    ax.set_title(
        "Generation efficiency by spatial family and timing regime\n(all sizes XS--XXL, marginalized over load/stress)"
    )
    ax.legend(title="Timing")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{FIG_DIR}/generation_efficiency.png", bbox_inches="tight")
    plt.close(fig)
    print("saved generation_efficiency.png")
    return results


# ---------------------------------------------------------------------------
# Emergent fleet size vs. request count, by timing regime, marginalized
# over type/load/stress, across ALL sizes XS..XXL.
# ---------------------------------------------------------------------------
def make_fleet_growth_figure(manifest: list[dict]) -> dict:
    results = {}
    fig, ax = plt.subplots(figsize=(8, 4))
    for timing in ScenarioTiming:
        xs, ys = [], []
        for size in ScenarioSize:
            if size == ScenarioSize.CUSTOM:
                continue
            rows = [
                row
                for row in manifest
                if row["size"] == size.value and row["timing"] == timing.value
            ]
            if not rows:
                continue
            nr_requests = [row["nr_requests"] for row in rows]
            fleet = [row["nr_agents"] for row in rows]
            xs.append(float(np.mean(nr_requests)))
            ys.append(float(np.mean(fleet)))
            results[(size, timing)] = {
                "n": len(rows),
                "mean_requests": float(np.mean(nr_requests)),
                "mean_fleet": float(np.mean(fleet)),
                "std_fleet": float(np.std(fleet)),
            }
        ax.plot(
            xs,
            ys,
            marker="o",
            label="Tight" if timing == ScenarioTiming.TIGHT else "Loose",
        )
    ax.set_xlabel("Mean number of requests (N)")
    ax.set_ylabel("Mean emergent fleet size")
    ax.set_title(
        "Emergent fleet size vs. instance scale (all sizes XS--XXL)\n(single-depot dynamic fleet growth, marginalized over type/load/stress)"
    )
    ax.legend(title="Timing")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{FIG_DIR}/fleet_growth.png", bbox_inches="tight")
    plt.close(fig)
    print("saved fleet_growth.png")
    return results


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SUITE_DIR.mkdir(parents=True, exist_ok=True)

    manifest = run_full_suite()
    plt.rcdefaults()  # the per-scenario plots change the global font settings

    r_eff = make_generation_efficiency_figure(manifest)
    print(
        "\n--- Table: generation efficiency "
        "(mean attempts +/- std, mean time [ms]), n per cell ---"
    )
    for (stype, timing), row in r_eff.items():
        print(
            f"{stype.value:>3} {timing.value:>2} (n={row['n']:3d}): "
            f"attempts={row['mean_attempts']:.2f}+/-{row['std_attempts']:.2f}  "
            f"time={row['mean_time_ms']:.1f} ms"
        )

    r_fleet = make_fleet_growth_figure(manifest)
    print("\n--- Table: emergent fleet size vs. request count, n per cell ---")
    for (size, timing), row in r_fleet.items():
        print(
            f"{size.value:>3} {timing.value:>2} (n={row['n']:3d}): "
            f"N={row['mean_requests']:.1f}  "
            f"fleet={row['mean_fleet']:.2f}+/-{row['std_fleet']:.2f}"
        )
